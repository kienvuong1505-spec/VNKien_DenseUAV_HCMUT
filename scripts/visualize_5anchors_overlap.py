# -*- coding: utf-8 -*-
"""Visualize 5 anchor points x1*..x5*, overlapping discs B(x_a*, R=76.8px),
different 3x8 Lebesgue descriptors per anchor, and rotation-consistent voting
on real DenseUAV images (SegFormer LoveDA masks).

Outputs:
  - results/segformer_mask_test/real_5anchors_overlap.png
  - results/segformer_mask_test/real_5anchors_voting_example.png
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tool.config import load_config  # noqa: E402
from tool.retrieval_metrics import load_vit_features, parse_gps_file, positions_for_labels  # noqa: E402
from models.geometry.pipeline import (  # noqa: E402
    MaskCache, GeometryFeatures, geometry_config, standard_view, read_image, analyse_mask,
)
from models.geometry.geometric_matching import GeometryMatcher  # noqa: E402
from models.geometry.rotation_alignment import rotation_match_curve  # noqa: E402
from models.hybrid.hybrid_similarity import vit_similarity, topk_indices  # noqa: E402
from scripts.evaluate_hybrid import align_dataset  # noqa: E402

MASK_CACHE = 'cache/masks/segformer_loveda'
GEOM_CACHE = 'cache/geometry/segformer_loveda_a5'
OUT_DIR = 'results/segformer_mask_test'

COLORS = ['#ff2222', '#00aaff', '#00dd55', '#cc44ff', '#ff9900']


def img_path_from_key(data_root, key):
    return os.path.join(data_root, 'test', *key.split('/'))


def load_masks(view, keys):
    wanted = set(keys)
    cache = MaskCache(os.path.join(MASK_CACHE, view))
    out = {}
    for shard in cache.iter_shards():
        for i, k in enumerate(shard['keys']):
            if k in wanted:
                out[k] = shard['binary'][i]
        if len(out) >= len(wanted):
            break
    return out


def overlay_mask(rgb, mask, color=(255, 110, 40), alpha=0.35):
    ov = rgb.astype(np.float32).copy()
    m = mask > 0
    ov[m] = (1.0 - alpha) * ov[m] + alpha * np.array(color, np.float32)
    return ov.astype(np.uint8)


def voting_curve_single(matcher, qi, gi):
    """Compute per-shift (t=0..7) consistent_multi vote score (max over scales s) for 1 pair (qi, gi)."""
    qs, gs = matcher.q_slots, matcher.g_slots
    q = matcher.qd[qi][qs][None, :, None, None]
    qv = matcher.qv[qi][qs][None, :, None, None]
    g = matcher.gd[[gi]][:, gs][:, None]
    gv = matcher.gv[[gi]][:, gs][:, None]
    score_all, t_vals = rotation_match_curve(
        q, g, mode='circular_shift', q_valid=qv, g_valid=gv)  # [1, Aq, Ag, S, T]
    if matcher.position_sigma > 0:
        alpha = t_vals[None, None, None, None, :] * (2.0 * math.pi / matcher.n_t)
        og = matcher.g_off[[gi]][:, gs][:, None, :, None, None, :]
        oq = matcher.q_off[qi][qs][None, :, None, None, None, :]
        ca, sa = np.cos(alpha), np.sin(alpha)
        sc_div = matcher.g_scales[None, None, None, :, None]
        rx = (ca * og[..., 0] - sa * og[..., 1]) / sc_div
        ry = (sa * og[..., 0] + ca * og[..., 1]) / sc_div
        d2 = (oq[..., 0] - rx) ** 2 + (oq[..., 1] - ry) ** 2
        score_all = score_all * np.exp(-d2 / (2.0 * matcher.position_sigma ** 2))
    q_ok = matcher.q_use[qi][qs]
    g_ok = matcher.g_use[[gi]][:, gs]
    q_act = np.flatnonzero(q_ok)
    score_q = np.where(g_ok[:, None, :, None, None], score_all[:, q_act], -2.0)
    best_q = np.maximum(score_q.max(axis=2), 0.0)  # [1, Mq, S, T]
    wq = np.maximum(matcher.q_conf[qi][qs][q_act], 1e-6)
    wq = wq / wq.sum()
    vote_st = (best_q * wq[None, :, None, None]).sum(axis=1)[0]  # [S, T]
    # Also compute max-pair per shift for comparison
    max_st = np.maximum(score_q, 0.0).max(axis=(1, 2))[0]  # [S, T]
    return vote_st.max(axis=0), max_st.max(axis=0), t_vals


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data_root', default=os.environ.get('DENSEUAV_DATA_ROOT', ''),
                    help='Path to DenseUAV dataset root (or set DENSEUAV_DATA_ROOT)')
    ap.add_argument('--out', default=OUT_DIR)
    args = ap.parse_args(argv)
    if not args.data_root:
        ap.error('Please pass --data_root or set DENSEUAV_DATA_ROOT.')
    data_root = args.data_root
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    cfg = load_config('configs/vit_lebesgue_segformer.yaml')
    g_cfg = geometry_config(cfg.get('geometry'))
    g_cfg['anchor_mode'] = 'consistent_multi'
    g_cfg['num_anchors'] = 5
    g_cfg['multi_agg'] = 'conf_mean'
    g_cfg['rotation_mode'] = 'circular_shift'
    g_cfg['scale_search'] = True

    q_raw = GeometryFeatures.load(os.path.join(GEOM_CACHE, 'query_drone.npz'))
    g_raw = GeometryFeatures.load(os.path.join(GEOM_CACHE, 'gallery_satellite.npz'))
    vit = load_vit_features('results/M4/pytorch_result_1.mat')
    vit, q_feats, g_feats = align_dataset(vit, q_raw, g_raw)

    matcher = GeometryMatcher(
        q_feats, g_feats,
        num_rings=g_cfg['num_rings'], num_sectors=g_cfg['num_sectors'],
        weight_function=g_cfg['weight_function'], normalization=g_cfg['normalization'],
        anchor_mode='consistent_multi', multi_agg='conf_mean',
        rotation_mode='circular_shift', scale_search=True,
        position_sigma=g_cfg['position_sigma'],
    )

    sim_v = vit_similarity(vit['query_f'], vit['gallery_f'])
    topk_idx = topk_indices(sim_v, 20)
    q_keys, g_keys = vit['query_key'], vit['gallery_key']
    q_labels, g_labels = vit['query_label'], vit['gallery_label']

    # Pick a clean class where BOTH UAV and True Satellite have 5 anchors and high consistent_multi score
    sat_by_ch = {}
    for gi, k in enumerate(g_keys):
        parts = k.split('/')
        sat_by_ch[(parts[1], os.path.splitext(parts[2])[0])] = gi

    best_pair = None
    for qi, qk in enumerate(q_keys):
        parts = qk.split('/')
        cls_id, h = parts[1], os.path.splitext(parts[2])[0]
        if h != 'H80':
            continue
        gi = sat_by_ch.get((cls_id, h))
        if gi is None:
            continue
        nu = int(q_feats.anchor_used[qi, 1:].sum())
        ns = int(g_feats.anchor_used[gi, 1:].sum())
        ru = float(q_feats.building_ratio[qi])
        rs = float(g_feats.building_ratio[gi])
        if nu == 5 and ns == 5 and 0.15 <= ru <= 0.45 and 0.15 <= rs <= 0.45:
            # Evaluate true vs hard negative in top-20
            tk = topk_idx[qi]
            negs = [idx for idx in tk if g_labels[idx] != q_labels[qi]]
            if not negs:
                continue
            neg_gi = int(negs[0])
            s_pair, sh_pair, _ = matcher.similarity(qi, [gi, neg_gi])
            gap = float(s_pair[0] - s_pair[1])
            if best_pair is None or (s_pair[0] > 0.70 and gap > best_pair[0]):
                best_pair = (gap, float(s_pair[0]), float(s_pair[1]), int(round(sh_pair[0])), qi, gi, neg_gi, cls_id, h)

    gap, s_true, s_neg, best_t, qi, gi, neg_gi, cls_id, h = best_pair
    print('Chosen real pair: class {} ({}) | s_true={:.3f} (t={} -> {} deg) vs s_neg={:.3f} (gap={:+.3f})'.format(
        cls_id, h, s_true, best_t, best_t * 45, s_neg, gap))

    qk, gk, nk = q_keys[qi], g_keys[gi], g_keys[neg_gi]
    q_masks = load_masks('query_drone', [qk])
    g_masks = load_masks('gallery_satellite', [gk, nk])

    uav_rgb = standard_view(read_image(img_path_from_key(data_root, qk)), 256, 'center_square')[:, :, ::-1]
    sat_rgb = standard_view(read_image(img_path_from_key(data_root, gk)), 256, 'center_square')[:, :, ::-1]
    neg_rgb = standard_view(read_image(img_path_from_key(data_root, nk)), 256, 'center_square')[:, :, ::-1]

    uav_info = analyse_mask(q_masks[qk], cfg=g_cfg)
    sat_info = analyse_mask(g_masks[gk], cfg=g_cfg)

    R_px = 76.8
    desc_q, _ = q_feats.descriptor(3, 8, 'linear', 'raw')
    desc_g, _ = g_feats.descriptor(3, 8, 'linear', 'raw')
    # scale index 1.0
    q_scales = list(q_feats.meta.get('scales', [1.0]))
    g_scales = list(g_feats.meta.get('scales', [1.0]))
    qb = q_scales.index(1.0) if 1.0 in q_scales else 0
    gb = g_scales.index(1.0) if 1.0 in g_scales else 0

    # =========================================================================
    # FIGURE 1: 5 Anchors + Overlapping Discs (R=76.8px) + Different 3x8 Descriptors
    # =========================================================================
    fig, axes = plt.subplots(2, 4, figsize=(18.5, 9.2), dpi=140)
    fig.suptitle(
        'Minh họa thực tế 5 điểm neo x1*..x5* và 5 hình tròn bán kính R = 76.8 px giao nhau — DenseUAV Class {} ({})'.format(
            cls_id, h),
        fontsize=13, fontweight='bold', y=0.98)

    rows = [
        ('UAV Query', uav_rgb, q_masks[qk], uav_info, q_feats.anchor_xy[qi, 1:6], desc_q[qi, 1:6, qb]),
        ('Satellite Gallery (cùng vị trí)', sat_rgb, g_masks[gk], sat_info, g_feats.anchor_xy[gi, 1:6], desc_g[gi, 1:6, gb]),
    ]

    for r_idx, (title, rgb, mask, info, anchors5, descs5) in enumerate(rows):
        # Compute pairwise distances among the 5 anchors
        dists = [np.linalg.norm(anchors5[a] - anchors5[b]) for a in range(5) for b in range(a + 1, 5)]
        n_overlap = sum(d < 2 * R_px for d in dists)
        d12 = float(np.linalg.norm(anchors5[0] - anchors5[1]))

        # Col 0: RGB + LoveDA Mask + Orthogonal Polygons + 5 Anchors numbered
        ax = axes[r_idx, 0]
        ax.imshow(overlay_mask(rgb, mask, alpha=0.32))
        for p in info['polygons']:
            ax.add_patch(MplPolygon(p.vertices, closed=True, fill=False, edgecolor='#ffee33', linewidth=1.4))
        ax.scatter([128], [128], c='cyan', marker='+', s=90, linewidths=2.0, zorder=5)
        for idx in range(5):
            x, y = anchors5[idx]
            ax.scatter([x], [y], c=COLORS[idx], s=130, edgecolors='white', linewidths=1.2, zorder=6)
            ax.text(x + 5, y - 5, 'x{}*'.format(idx + 1), color='white', fontsize=9, fontweight='bold',
                    bbox=dict(facecolor=COLORS[idx], alpha=0.85, pad=1.2, edgecolor='none'), zorder=7)
        ax.set_xlim(0, 256)
        ax.set_ylim(256, 0)
        ax.set_title('{} — 5 góc neo 90°\n(dấu + xanh = tâm ảnh c)'.format(title), fontsize=9.8, fontweight='bold')
        ax.axis('off')

        # Col 1: 5 Overlapping Discs B(x_a*, R=76.8px)
        ax = axes[r_idx, 1]
        ax.imshow(overlay_mask(rgb, mask, alpha=0.25))
        for idx in range(5):
            x, y = anchors5[idx]
            ax.add_patch(Circle((x, y), R_px, facecolor=COLORS[idx], alpha=0.10, edgecolor=COLORS[idx],
                                linewidth=1.8, linestyle='--'))
            ax.scatter([x], [y], c=COLORS[idx], s=90, edgecolors='white', linewidths=1.0, zorder=6)
            ax.text(x + 4, y - 4, str(idx + 1), color='white', fontsize=8.5, fontweight='bold',
                    bbox=dict(facecolor=COLORS[idx], alpha=0.85, pad=1.0, edgecolor='none'), zorder=7)
        # Draw line between x1* and x2* to show distance < 2R
        ax.plot([anchors5[0, 0], anchors5[1, 0]], [anchors5[0, 1], anchors5[1, 1]],
                color='yellow', linewidth=1.8, linestyle='-', zorder=5)
        ax.set_xlim(0, 256)
        ax.set_ylim(256, 0)
        ax.set_title('5 vòng tròn R = 76.8 px (2R = 153.6 px)\nGiao nhau: {}/10 cặp | d(x1*,x2*) = {:.1f} px'.format(
            n_overlap, d12), fontsize=9.5, fontweight='bold')
        ax.axis('off')

        # Col 2: Lebesgue 3x8 descriptor at Anchor 1 (x1*)
        w1 = descs5[0]
        w2 = descs5[1]
        vmax = max(float(w1.max()), float(w2.max()), 1e-6)
        ax = axes[r_idx, 2]
        im1 = ax.imshow(w1, cmap='inferno', vmin=0.0, vmax=vmax, aspect='auto')
        ax.set_title('Vector Lebesgue 24D tại x1* (đỏ)\n||W(x1*)||_1 = {:.3f}'.format(float(w1.sum())),
                     fontsize=9.5, color='#bb1111', fontweight='bold')
        ax.set_xlabel('8 múi góc (0° → 315°)', fontsize=8.5)
        ax.set_ylabel('3 vành (trong → ngoài)', fontsize=8.5)
        ax.set_xticks(range(8))
        ax.set_xticklabels(['0°', '45°', '90°', '135°', '180°', '225°', '270°', '315°'], fontsize=7.5)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(['Vành 1', 'Vành 2', 'Vành 3'], fontsize=8)
        plt.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)

        # Col 3: Lebesgue 3x8 descriptor at Anchor 2 (x2*)
        ax = axes[r_idx, 3]
        im2 = ax.imshow(w2, cmap='inferno', vmin=0.0, vmax=vmax, aspect='auto')
        cos12 = float((w1 * w2).sum() / max(np.linalg.norm(w1) * np.linalg.norm(w2), 1e-12))
        ax.set_title('Vector Lebesgue 24D tại x2* (xanh)\n||W(x2*)||_1 = {:.3f} | cos(x1*, x2*) = {:.2f}'.format(
            float(w2.sum()), cos12), fontsize=9.5, color='#0066aa', fontweight='bold')
        ax.set_xlabel('8 múi góc (0° → 315°)', fontsize=8.5)
        ax.set_xticks(range(8))
        ax.set_xticklabels(['0°', '45°', '90°', '135°', '180°', '225°', '270°', '315°'], fontsize=7.5)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(['Vành 1', 'Vành 2', 'Vành 3'], fontsize=8)
        plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig1_path = os.path.join(out_dir, 'real_5anchors_overlap.png')
    fig.savefig(fig1_path, dpi=220, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', fig1_path)

    # =========================================================================
    # FIGURE 2: Rotation Voting Curve (2x2 readable grid for A4 report)
    # =========================================================================
    vote_true, max_true, t_vals = voting_curve_single(matcher, qi, gi)
    vote_neg, max_neg, _ = voting_curve_single(matcher, qi, neg_gi)
    degs = t_vals * 45.0

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.6), dpi=300)
    fig.suptitle(
        'Đồng thuận 5 góc neo theo góc xoay — Lớp {} ({}) so với ứng viên sai Top-20 ({})'.format(
            cls_id, h, str(g_labels[neg_gi]).zfill(6)),
        fontsize=13.5, fontweight='bold', y=0.99)

    img_panels = [
        (axes[0, 0], uav_rgb, q_masks[qk], q_feats.anchor_xy[qi, 1:6],
         '(a) Ảnh UAV truy vấn ({})\n5 góc neo tin cậy'.format(cls_id)),
        (axes[0, 1], sat_rgb, g_masks[gk], g_feats.anchor_xy[gi, 1:6],
         '(b) Vệ tinh ĐÚNG ({})\ns_L = {:.3f} tại góc {}°'.format(cls_id, s_true, best_t * 45)),
        (axes[1, 0], neg_rgb, g_masks[nk], g_feats.anchor_xy[neg_gi, 1:6],
         '(c) Vệ tinh SAI trong Top-20 ({})\ns_L = {:.3f}'.format(str(g_labels[neg_gi]).zfill(6), s_neg)),
    ]
    for ax, rgb, mask, anc, ttl in img_panels:
        ax.imshow(overlay_mask(rgb, mask, alpha=0.30))
        for idx in range(5):
            x, y = anc[idx]
            ax.add_patch(Circle((x, y), R_px, fill=False, edgecolor=COLORS[idx],
                                linewidth=1.6, linestyle='--', alpha=0.80))
            ax.scatter([x], [y], c=COLORS[idx], s=110, edgecolors='white', linewidths=1.3, zorder=6)
        ax.set_xlim(0, 256)
        ax.set_ylim(256, 0)
        ax.set_title(ttl, fontsize=11.5, fontweight='bold', pad=7)
        ax.axis('off')

    ax = axes[1, 1]
    ax.plot(degs, vote_true, 'o-', color='#008833', linewidth=2.6, markersize=7,
            label='ĐÚNG: đồng thuận 5 góc (max={:.3f})'.format(vote_true.max()))
    ax.plot(degs, vote_neg, 's--', color='#cc2222', linewidth=2.2, markersize=6.5,
            label='SAI: đồng thuận 5 góc (max={:.3f})'.format(vote_neg.max()))
    ax.plot(degs, max_neg, '^:', color='#f97316', linewidth=2.0, markersize=6, alpha=0.90,
            label='SAI: cặp góc tốt nhất (max={:.3f})'.format(max_neg.max()))
    ax.set_xticks(degs)
    ax.set_xticklabels(['{}°'.format(int(d)) for d in degs], fontsize=10.2)
    ax.tick_params(axis='y', labelsize=10.2)
    ax.set_ylim(0.0, 1.42)                      # room for the legend above the curves
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.set_xlabel('Góc xoay chung t (độ)', fontsize=11.2)
    ax.set_ylabel('Điểm tương đồng Lebesgue s_L', fontsize=11.2)
    ax.set_title('(d) Đường cong đồng thuận theo góc xoay', fontsize=11.5, fontweight='bold', pad=7)
    ax.grid(True, linestyle='--', alpha=0.45)
    ax.legend(loc='upper right', fontsize=9.8, framealpha=0.94)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig2_path = os.path.join(out_dir, 'real_5anchors_voting_example.png')
    fig.savefig(fig2_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved:', fig2_path)


if __name__ == '__main__':
    main()
