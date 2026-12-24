# -*- coding: utf-8 -*-
"""Live single-UAV-image geo-localization demo (Windows/CPU & GPU compatible).

Runs genuine forward inference of a trained DenseUAV_unified model (e.g. M4:
ViT-B/16 + RDR-Head + ContinuousLoss) on ONE user-selected UAV image, matches
against the pre-computed offline satellite gallery features (18,198 tiles),
computes Top-K predictions, inter-location confidence margin m_V(q), predicted
GPS coordinates, Haversine distance error (if ground-truth class is known),
and saves a clean Top-5 visual figure.

Example:
    python scripts/demo_single_uav.py \
        --image "/path/to/DenseUAV/test/query_drone/002450/H90.JPG" \
        --checkpoint results/M4/best.pth \
        --config configs/vit_radial.yaml \
        --features results/M4/pytorch_result_1.mat \
        --gps "/path/to/DenseUAV/Dense_GPS_ALL.txt" \
        --gallery_dir "/path/to/DenseUAV/test/gallery_satellite" \
        --out results/demo_002450.png
"""
from __future__ import division, print_function

import argparse
import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

# Windows consoles default to a legacy code page that cannot print Vietnamese
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tool.visual.heatmap import load_unified_model, build_eval_transform  # noqa: E402
from tool.retrieval_metrics import load_vit_features, parse_gps_file, haversine_m  # noqa: E402
from models.hybrid.confidence_fusion import vit_margin  # noqa: E402


@torch.no_grad()
def extract_single_uav_embedding(model, pil_img, height=224, width=224, device=None):
    """Run live forward pass on a single UAV image -> L2-normalized embedding [D]."""
    dev = device or next(model.parameters()).device
    tf = build_eval_transform(height, width)
    x = tf(pil_img.convert('RGB')).unsqueeze(0).to(dev)
    # Use drone branch of Siamese model (shared weights)
    t0 = time.perf_counter()
    _, feat = model.forward_single(x) if hasattr(model, 'forward_single') else model(x, None)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    # Match test.py feature normalization: normalize each branch then flatten & normalize
    if isinstance(feat, (list, tuple)):
        parts = [F.normalize(p.float(), dim=1) for p in feat]
        emb = torch.cat(parts, dim=1)
    elif feat.ndim == 3:
        # [1, 512, N_b] -> L2 normalize along dim=1 (channel) then flatten
        fnorm = torch.norm(feat.float(), p=2, dim=1, keepdim=True) * np.sqrt(feat.size(2))
        emb = (feat.float() / fnorm.clamp_min(1e-12)).reshape(1, -1)
    else:
        emb = feat.float().reshape(1, -1)
    emb = F.normalize(emb, dim=1).squeeze(0).cpu().numpy().astype(np.float32)
    return emb, elapsed_ms


def resolve_gallery_image_path(gallery_key, gallery_dir):
    """Map 'gallery_satellite/002450/H90.tif' -> '<gallery_dir>/002450/H90.tif'."""
    parts = gallery_key.replace('\\', '/').split('/')
    if len(parts) >= 2:
        cand = os.path.join(gallery_dir, parts[-2], parts[-1])
        if os.path.isfile(cand):
            return cand
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--image', required=True, help='Path to a single UAV query image (.JPG/.png)')
    ap.add_argument('--checkpoint', default='results/M4/best.pth', help='Trained M4 checkpoint (.pth)')
    ap.add_argument('--config', default='configs/vit_radial.yaml', help='Model YAML config')
    ap.add_argument('--features', default='results/M4/pytorch_result_1.mat',
                    help='Pre-extracted gallery features (.mat or .npz)')
    ap.add_argument('--gps', default='', help='Optional Dense_GPS_ALL.txt for GPS & metre error')
    ap.add_argument('--gallery_dir', default='',
                    help='Optional gallery_satellite directory to render Top-K satellite thumbnails')
    ap.add_argument('--rotate', default=0.0, type=float,
                    help='Optional counter-clockwise rotation (degrees) applied to UAV image before inference')
    ap.add_argument('--topk', default=5, type=int, help='Number of top satellite candidates to display')
    ap.add_argument('--out', default='results/demo_single_uav.png', help='Output visualization PNG')
    ap.add_argument('--device', default='', help='cpu or cuda (default: auto)')
    args = ap.parse_args(argv)

    dev = torch.device(args.device) if args.device else (
        torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    )
    print('[1/4] Loading model {} from {} on {} ...'.format(args.config, args.checkpoint, dev))
    model, opt, dev = load_unified_model(args.config, args.checkpoint, device=dev)

    print('[2/4] Loading offline gallery features from {} ...'.format(args.features))
    feat_data = load_vit_features(args.features)
    gf = feat_data['gallery_f'].astype(np.float32)
    gf = gf / np.maximum(np.linalg.norm(gf, axis=1, keepdims=True), 1e-12)
    g_labels = feat_data['gallery_label']
    g_keys = feat_data['gallery_key']

    gps_map = parse_gps_file(args.gps) if (args.gps and os.path.isfile(args.gps)) else {}

    print('[3/4] Running LIVE inference on UAV image: {} ...'.format(args.image))
    pil_img = Image.open(args.image).convert('RGB')
    if abs(args.rotate) > 1e-6:
        pil_img = pil_img.rotate(args.rotate, resample=Image.BICUBIC, expand=False)
        print('      Applied rotation: {:.1f} deg'.format(args.rotate))

    q_emb, infer_ms = extract_single_uav_embedding(model, pil_img, opt.h, opt.w, device=dev)

    t_ret = time.perf_counter()
    sims = gf @ q_emb
    k_eval = min(20, len(sims))
    top_idx = np.argpartition(-sims, kth=k_eval - 1)[:k_eval]
    top_idx = top_idx[np.argsort(-sims[top_idx])]
    top_scores = sims[top_idx]
    ret_ms = (time.perf_counter() - t_ret) * 1000.0

    margin_val = float(vit_margin(top_scores[None, :], rank_gap=6)[0])
    gt_cls = os.path.basename(os.path.dirname(os.path.abspath(args.image)))
    gt_ll = gps_map.get(gt_cls)

    print('\n================ DEMO LOCALIZATION RESULT ================')
    print('UAV Image       : {}'.format(args.image))
    print('Inference time  : {:.1f} ms (ViT-B/16 + RDR-Head on {})'.format(infer_ms, dev.type.upper()))
    print('Retrieval time  : {:.2f} ms (vs {:,} gallery satellite tiles)'.format(ret_ms, len(gf)))
    print('Margin m_V(q)   : {:.4f} (s_V^(1) - s_V^(7))'.format(margin_val))
    if gt_ll is not None:
        print('Ground-truth    : class {} | GPS = ({:.6f}E, {:.6f}N)'.format(gt_cls, gt_ll[0], gt_ll[1]))

    print('\nTop-{} Satellite Matches:'.format(args.topk))
    rows = []
    for r in range(min(args.topk, len(top_idx))):
        gi = int(top_idx[r])
        cls_str = str(int(g_labels[gi])).zfill(6)
        sc = float(top_scores[r])
        g_ll = gps_map.get(cls_str)
        err_m = float(haversine_m(gt_ll[0], gt_ll[1], g_ll[0], g_ll[1])) if (gt_ll and g_ll) else None
        is_hit = (cls_str == gt_cls)
        status = 'MATCH' if is_hit else 'DIFF'
        err_str = '{:.1f} m'.format(err_m) if err_m is not None else 'N/A'
        gps_str = '({:.6f}E, {:.6f}N)'.format(g_ll[0], g_ll[1]) if g_ll else 'N/A'
        print('  #{} | class {} [{}] | cos={:.4f} | err={} | GPS={} | {}'.format(
            r + 1, cls_str, status, sc, err_str, gps_str, g_keys[gi]))
        rows.append((r + 1, cls_str, sc, err_m, g_ll, g_keys[gi], is_hit))
    print('==========================================================\n')

    # Render visual summary PNG
    if args.gallery_dir and os.path.isdir(args.gallery_dir):
        n_cols = 1 + len(rows)
        fig, axes = plt.subplots(1, n_cols, figsize=(3.1 * n_cols, 3.8), dpi=250)
        axes[0].imshow(pil_img.resize((256, 256), Image.BICUBIC))
        gt_txt = 'GT: {}'.format(gt_cls) if gt_ll else 'Query UAV'
        axes[0].set_title('Truy vấn UAV\n{} | {:.0f} ms'.format(gt_txt, infer_ms),
                          fontsize=9.5, fontweight='bold', color='#1d4ed8')
        axes[0].add_patch(Rectangle((2, 2), 251, 251, fill=False, edgecolor='#2563eb', lw=3.0))
        axes[0].axis('off')

        for r, cls_str, sc, err_m, g_ll, g_key, is_hit in rows:
            ax = axes[r]
            img_p = resolve_gallery_image_path(g_key, args.gallery_dir)
            if img_p:
                ax.imshow(Image.open(img_p).convert('RGB').resize((256, 256), Image.BICUBIC))
            else:
                ax.text(0.5, 0.5, g_key, ha='center', va='center')
            col = '#15803d' if is_hit else '#dc2626'
            tag = 'ĐÚNG' if is_hit else 'SAI'
            err_t = ' ({:.1f}m)'.format(err_m) if err_m is not None else ''
            ax.set_title('#{} [{}] {}\ncos={:.3f}{}'.format(r, tag, cls_str, sc, err_t),
                         fontsize=9.2, fontweight='bold', color=col)
            ax.add_patch(Rectangle((2, 2), 251, 251, fill=False, edgecolor=col, lw=3.2))
            ax.axis('off')

        fig.suptitle('Demo định vị trực tiếp 1 ảnh UAV bằng M4 (ViT-B/16 + RDR-Head) | Margin m_V(q) = {:.3f}'.format(
            margin_val), fontsize=10.5, fontweight='bold', y=0.99)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(args.out, dpi=250, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print('[4/4] Saved visual demo result to:', args.out)


if __name__ == '__main__':
    main()
