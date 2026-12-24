# -*- coding: utf-8 -*-
"""Test SegFormer (LoveDA, building-only class) mask on real DenseUAV building images.

Usage:
    python scripts/test_segformer_mask.py \
        --data_root "/path/to/DenseUAV" \
        --config configs/vit_lebesgue_segformer.yaml \
        --classes 002838,002450,002297 \
        --out results/segformer_mask_test
"""
from __future__ import division, print_function

import argparse
import math
import os
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon as MplPolygon
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tool.config import load_config, add_config_args  # noqa: E402
from models.geometry.building_segmentation import BuildingSegmenter  # noqa: E402
from models.geometry.pipeline import (  # noqa: E402
    standard_view, read_image, geometry_config, analyse_mask,
)
from models.geometry.lebesgue_core import resolve_radius  # noqa: E402


def find_image(data_root, split, view, cls_id, height='H80'):
    d = os.path.join(data_root, split, view, cls_id)
    if not os.path.isdir(d):
        return None
    cands = sorted(f for f in os.listdir(d) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif')))
    for f in cands:
        if os.path.splitext(f)[0] == height:
            return os.path.join(d, f)
    return os.path.join(d, cands[0]) if cands else None


def draw_lebesgue_grid(ax, anchor_xy, r_px, n_rings=3, n_sectors=8):
    cx, cy = float(anchor_xy[0]), float(anchor_xy[1])
    for k in range(1, n_rings + 1):
        rk = r_px * k / float(n_rings)
        ax.add_patch(Circle((cx, cy), rk, fill=False, edgecolor='#00ffcc', linewidth=1.2, linestyle='--'))
    for j in range(n_sectors):
        theta = 2.0 * math.pi * j / float(n_sectors)
        x1 = cx + r_px * math.cos(theta)
        y1 = cy - r_px * math.sin(theta)
        ax.plot([cx, x1], [cy, y1], color='#00ffcc', linewidth=1.0, alpha=0.85)


def run_segmenter(seg, img_bgr, device, mask_size=256):
    rgb = img_bgr[:, :, ::-1].copy()
    x = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    out = seg(x.to(device))
    prob = out['building_probability'][0, 0].float().cpu().numpy()
    if prob.shape[0] != mask_size:
        prob = cv2.resize(prob, (mask_size, mask_size), interpolation=cv2.INTER_AREA)
    binary = (prob >= seg.threshold).astype(np.uint8)
    conf = float(np.abs(2.0 * prob - 1.0).mean())
    return prob, binary, conf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    add_config_args(ap)
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--split', default='test', choices=['test', 'train'])
    ap.add_argument('--classes', default='002838,002450,002297')
    ap.add_argument('--height', default='H80')
    ap.add_argument('--out', default='results/segformer_mask_test')
    ap.add_argument('--device', default='auto')
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    g_cfg = geometry_config(cfg.get('geometry'))
    seg_cfg = dict(cfg.get('segmentation') or {})
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device

    print('Loading SegFormer:', seg_cfg.get('model_id'), 'on', device)
    seg = BuildingSegmenter.from_config(seg_cfg).to(device).eval()
    print('Segmenter info:', seg.info)

    os.makedirs(args.out, exist_ok=True)
    mask_size = int(g_cfg['mask_size'])
    seg_size = int(seg_cfg.get('input_size') or 512)
    r_px, _, _ = resolve_radius(g_cfg['radius'], g_cfg['radius_mode'], (mask_size, mask_size))

    uav_view = 'query_drone' if args.split == 'test' else 'drone'
    sat_view = 'gallery_satellite' if args.split == 'test' else 'satellite'

    for cls_id in [c.strip() for c in args.classes.split(',') if c.strip()]:
        uav_path = find_image(args.data_root, args.split, uav_view, cls_id, args.height)
        sat_path = find_image(args.data_root, args.split, sat_view, cls_id, args.height)
        if not uav_path or not sat_path:
            print('Skipping class {} (missing image)'.format(cls_id))
            continue

        fig, axes = plt.subplots(2, 5, figsize=(20, 8.2), dpi=140)
        fig.suptitle(
            'SegFormer (LoveDA, Building-only) — DenseUAV Class {} ({}) | model: {}'.format(
                cls_id, args.height, seg_cfg.get('model_id')),
            fontsize=13, fontweight='bold')

        for row_idx, (tag, path) in enumerate([('UAV', uav_path), ('Satellite', sat_path)]):
            raw = read_image(path)
            seg_view = standard_view(raw, seg_size, g_cfg['input_view'])
            disp_bgr = standard_view(seg_view, mask_size, 'full')
            disp_rgb = disp_bgr[:, :, ::-1]

            prob, binary, conf = run_segmenter(seg, seg_view, device, mask_size=mask_size)
            info = analyse_mask(binary, prob=prob, cfg=g_cfg)
            clean_bin = info['mask']
            ratio = float(clean_bin.mean()) * 100.0
            slot = 0 if g_cfg['anchor_mode'] == 'image_center' or info['fallback'] else 1
            anchor = info['anchor_xy'][slot]

            # Save raw building-only binary mask PNG (safe for Unicode Windows paths)
            mask_png_path = os.path.join(args.out, '{}_{}_building_mask.png'.format(cls_id, tag.lower()))
            ok, buf = cv2.imencode('.png', (clean_bin * 255).astype(np.uint8))
            if ok:
                buf.tofile(mask_png_path)

            # Col 0: RGB
            axes[row_idx, 0].imshow(disp_rgb)
            axes[row_idx, 0].set_title('{} — RGB'.format(tag), fontsize=10)
            axes[row_idx, 0].axis('off')

            # Col 1: Soft building probability
            axes[row_idx, 1].imshow(prob, cmap='magma', vmin=0.0, vmax=1.0)
            axes[row_idx, 1].set_title('Building Prob (conf={:.2f})'.format(conf), fontsize=10)
            axes[row_idx, 1].axis('off')

            # Col 2: Building-only binary mask
            axes[row_idx, 2].imshow(clean_bin, cmap='gray', vmin=0, vmax=1)
            axes[row_idx, 2].set_title('Building-Only Mask ({:.1f}%)'.format(ratio), fontsize=10)
            axes[row_idx, 2].axis('off')

            # Col 3: Overlay on RGB
            ov = disp_rgb.astype(np.float32).copy()
            m = clean_bin > 0
            ov[m] = 0.45 * ov[m] + 0.55 * np.array([255, 80, 40], np.float32)
            axes[row_idx, 3].imshow(ov.astype(np.uint8))
            axes[row_idx, 3].set_title('Overlay (Red = Building)', fontsize=10)
            axes[row_idx, 3].axis('off')

            # Col 4: Polygons + Anchor x* + Lebesgue 3x8 Grid
            axes[row_idx, 4].imshow(disp_rgb)
            for poly in info['polygons']:
                verts = poly.vertices if hasattr(poly, 'vertices') else poly
                if len(verts) >= 3:
                    axes[row_idx, 4].add_patch(
                        MplPolygon(verts, closed=True, fill=False, edgecolor='#ffe600', linewidth=1.6))
            draw_lebesgue_grid(axes[row_idx, 4], anchor, r_px, g_cfg['num_rings'], g_cfg['num_sectors'])
            axes[row_idx, 4].plot(anchor[0], anchor[1], marker='*', color='#ff2222', markersize=12,
                                  markeredgecolor='white', markeredgewidth=0.8)
            axes[row_idx, 4].set_xlim(0, mask_size)
            axes[row_idx, 4].set_ylim(mask_size, 0)
            axes[row_idx, 4].set_title(
                'Polygons ({}) + Anchor x*{}'.format(
                    len(info['polygons']), ' [fallback]' if info['fallback'] else ''),
                fontsize=10)
            axes[row_idx, 4].axis('off')

            print('[{} {}] building={:.1f}% | conf={:.3f} | polys={} | anchor=({:.1f},{:.1f}) | fallback={}'.format(
                cls_id, tag, ratio, conf, len(info['polygons']), anchor[0], anchor[1], info['fallback']))

        fig.tight_layout()
        panel_path = os.path.join(args.out, 'segformer_mask_{}.png'.format(cls_id))
        fig.savefig(panel_path, dpi=140, bbox_inches='tight')
        plt.close(fig)
        print('Saved:', panel_path)


if __name__ == '__main__':
    main()
