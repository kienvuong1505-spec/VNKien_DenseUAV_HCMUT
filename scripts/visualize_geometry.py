# -*- coding: utf-8 -*-
"""Visualize the Lebesgue Building Geometry pipeline and Top-K hybrid retrieval on real DenseUAV pairs.

    python scripts/visualize_geometry.py \
        --data_root <DenseUAV> \
        --mask_cache cache/masks/heuristic_dryrun \
        --features results/vit_s_fsra_b2/pytorch_result_1.mat \
        --geometry cache/geometry/heuristic_dryrun \
        --config configs/vit_lebesgue_hybrid.yaml \
        --out results/visualizations

Produces:
  1. pair_<class>_geometry.png : 2x6 panel (Row 1 = UAV Query, Row 2 = True Satellite Gallery)
     showing RGB, Soft Mask, Binary Mask, Polygons + Anchor x*, Ring-Sector Partition, and
     Lebesgue Descriptor W(x*) + Rotation Alignment curve.
  2. topk_retrieval_comparison.png (when --features and --geometry are given): Top-5 gallery images
     before and after Hybrid ViT + Lebesgue re-ranking.
  3. visualization_summary.json : metadata and quality signals of the rendered images.
"""
from __future__ import division, print_function

import argparse
import json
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
from tool.config import load_config, add_config_args  # noqa: E402
from models.geometry.pipeline import (MaskCache, analyse_mask, soft_to_size, standard_view,  # noqa: E402
                                      read_image, geometry_config, GeometryFeatures)
from models.geometry.lebesgue_core import raster_descriptor, resolve_radius, normalize_descriptor, cell_areas  # noqa: E402
from models.geometry.rotation_alignment import rotation_match, roll_sectors  # noqa: E402
from models.geometry.building_segmentation import heuristic_builtup_probability  # noqa: E402
from models.geometry.quality import laplacian_variance, DEFAULTS as QUALITY_DEFAULTS  # noqa: E402


def _load_cached_mask_map(mask_cache_dir, view, wanted_keys=None):
    if not mask_cache_dir:
        return {}, False
    cdir = os.path.join(mask_cache_dir, view)
    cache = MaskCache(cdir)
    if not os.path.isfile(cache.meta_path()):
        return {}, False
    meta = cache.read_meta()
    validated = bool(meta.get('segmenter', {}).get('validated', False))
    out = {}
    for shard in cache.iter_shards():
        S = shard['size']
        for i, k in enumerate(shard['keys']):
            if wanted_keys is not None and k not in wanted_keys:
                continue
            out[k] = dict(binary=shard['binary'][i], soft=soft_to_size(shard['soft'][i], S),
                          lap_var=float(shard['lap_var'][i]), seg_conf=float(shard['seg_conf'][i]))
        if wanted_keys is not None and len(out) >= len(wanted_keys):
            break
    return out, validated


def _find_first_image(folder):
    for fn in sorted(os.listdir(folder)):
        if fn.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.bmp')):
            return fn, os.path.join(folder, fn)
    raise FileNotFoundError("no image in {}".format(folder))


def _draw_partition(ax, anchor_xy, r_px, n_rings, n_sectors):
    cx, cy = float(anchor_xy[0]), float(anchor_xy[1])
    for k in range(1, n_rings + 1):
        rk = r_px * k / float(n_rings)
        ax.add_patch(Circle((cx, cy), rk, fill=False, edgecolor='#00ffcc', linewidth=1.2, linestyle='--'))
    for j in range(n_sectors):
        theta = 2.0 * math.pi * j / float(n_sectors)
        x1 = cx + r_px * math.cos(theta)
        y1 = cy - r_px * math.sin(theta)
        ax.plot([cx, x1], [cy, y1], color='#00ffcc', linewidth=1.0, alpha=0.85)


def render_pair_figure(cls_id, uav_rgb, sat_rgb, uav_prob, sat_prob, uav_info, sat_info,
                       w_uav, w_sat, r_px, g_cfg, out_path):
    S = uav_rgb.shape[0]
    n_r, n_t = int(g_cfg['num_rings']), int(g_cfg['num_sectors'])

    # Compute rotation alignment curve across all integer shifts t = 0 .. n_t - 1
    shifts = np.arange(n_t)
    cos_curve = []
    for t in shifts:
        sc, _ = rotation_match(w_uav, roll_sectors(w_sat, t), mode='none')
        cos_curve.append(float(sc))
    best_s, best_t = rotation_match(w_uav, w_sat, mode=g_cfg.get('rotation_mode', 'circular_shift'))

    fig, axes = plt.subplots(2, 6, figsize=(22, 7.5), dpi=130)
    fig.suptitle(
        'Class {} — UAV Query vs Satellite Gallery | Anchor mode: {} | Rings×Sectors: {}×{} | f={}'.format(
            cls_id, g_cfg['anchor_mode'], n_r, n_t, g_cfg['weight_function']),
        fontsize=13, fontweight='bold')

    rows_data = [
        ('UAV Query', uav_rgb, uav_prob, uav_info, w_uav),
        ('Satellite Gallery', sat_rgb, sat_prob, sat_info, roll_sectors(w_sat, int(round(float(best_t))))),
    ]

    for r_idx, (label, rgb, prob, info, desc) in enumerate(rows_data):
        # 1. RGB
        ax = axes[r_idx, 0]
        ax.imshow(rgb)
        ax.set_title('{} — RGB'.format(label), fontsize=10)
        ax.axis('off')

        # 2. Soft probability mask
        ax = axes[r_idx, 1]
        im = ax.imshow(prob, cmap='magma', vmin=0.0, vmax=1.0)
        ax.set_title('Soft Mask (conf={:.2f})'.format(info['signals']['seg_confidence']), fontsize=10)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # 3. Binary mask
        ax = axes[r_idx, 2]
        ax.imshow(info['mask'], cmap='gray', vmin=0, vmax=1)
        ax.set_title('Binary Mask (ratio={:.1f}%)'.format(100.0 * info['signals']['building_ratio']), fontsize=10)
        ax.axis('off')

        # 4. Polygon contours + Anchor x*
        ax = axes[r_idx, 3]
        ax.imshow(rgb)
        for p in info['polygons']:
            ax.add_patch(MplPolygon(p.vertices, closed=True, fill=True, facecolor='#ff880044',
                                    edgecolor='#ffaa00', linewidth=1.6))
            ax.scatter(p.vertices[:, 0], p.vertices[:, 1], c='#ffff00', s=18, zorder=4)
        # Image centre c
        ax.scatter([S / 2.0], [S / 2.0], c='#00ffff', marker='+', s=90, linewidths=2.0, label='centre c', zorder=5)
        # Selected primary anchor x*
        slot = 0 if g_cfg['anchor_mode'] == 'image_center' or info['fallback'] else 1
        ax_xy = info['anchor_xy'][slot]
        ax.scatter([ax_xy[0]], [ax_xy[1]], c='#ff1133', marker='*', s=160, edgecolors='white',
                   linewidths=0.8, label='x*', zorder=6)
        # Additional multi-anchors
        for m_i in range(2, len(info['anchor_xy'])):
            if info['anchor_used'][m_i]:
                mxy = info['anchor_xy'][m_i]
                ax.scatter([mxy[0]], [mxy[1]], c='#ff8800', marker='*', s=100, zorder=5)
        ax.set_xlim(0, S)
        ax.set_ylim(S, 0)
        ax.set_title('Polygons ({}) & x* ({})'.format(
            len(info['polygons']), 'fallback->c' if info['fallback'] else 'vertex'), fontsize=10)
        ax.legend(loc='lower right', fontsize=8, framealpha=0.7)
        ax.axis('off')

        # 5. Ring-Sector Partition overlaid on RGB + mask
        ax = axes[r_idx, 4]
        blend = (0.65 * rgb.astype(np.float32) + 0.35 * (info['mask'][..., None] * np.array([255, 120, 40]))).astype(np.uint8)
        ax.imshow(blend)
        _draw_partition(ax, ax_xy, r_px, n_r, n_t)
        ax.scatter([ax_xy[0]], [ax_xy[1]], c='#ff1133', marker='*', s=140, zorder=6)
        ax.set_xlim(0, S)
        ax.set_ylim(S, 0)
        ax.set_title('Ring-Sector Partition (R={:.0f}px)'.format(r_px), fontsize=10)
        ax.axis('off')

        # 6. Descriptor Heatmap (Row 0) / Rotation Alignment (Row 1)
        ax = axes[r_idx, 5]
        if r_idx == 0:
            im_d = ax.imshow(w_uav, aspect='auto', cmap='viridis')
            ax.set_xlabel('Sector j (0..{})'.format(n_t - 1), fontsize=9)
            ax.set_ylabel('Ring k (0..{})'.format(n_r - 1), fontsize=9)
            ax.set_title('UAV Descriptor W_q [{}×{}]'.format(n_r, n_t), fontsize=10)
            plt.colorbar(im_d, ax=ax, fraction=0.046, pad=0.04)
        else:
            degs = shifts * (360.0 / n_t)
            ax.plot(degs, cos_curve, marker='o', color='#1f77b4', linewidth=2.0, label='circular shift')
            best_deg = float(best_t) * (360.0 / n_t)
            ax.axvline(best_deg, color='#d62728', linestyle='--',
                       label='best={:.1f}° (s_L={:.3f})'.format(best_deg, float(best_s)))
            ax.set_xlabel('Rotation shift (deg)', fontsize=9)
            ax.set_ylabel('Cosine similarity', fontsize=9)
            ax.set_ylim(-0.05, 1.05)
            ax.grid(True, alpha=0.3)
            ax.legend(loc='lower right', fontsize=8)
            ax.set_title('Rotation Alignment s_L(q, g)', fontsize=10)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


def render_topk_comparison(data_root, F, q_feats, g_feats, g_cfg, h_cfg, out_path, max_examples=3):
    """Render Top-5 retrieved gallery images BEFORE and AFTER Hybrid re-ranking."""
    from models.hybrid.hybrid_similarity import vit_similarity, topk_indices, rerank_topk
    from models.geometry.geometric_matching import GeometryMatcher
    from models.hybrid.confidence_fusion import pair_confidence, effective_alpha, margin_gate_weight

    F_al, q_al, g_al = F, q_feats, g_feats
    q_idx = q_al.align(F_al['query_key'])
    g_idx = g_al.align(F_al['gallery_key'])
    q_al = q_al.take(q_idx)
    g_al = g_al.take(g_idx)

    sim_v = vit_similarity(F_al['query_f'], F_al['gallery_f'])
    K = min(int(h_cfg.get('top_k', 20)), sim_v.shape[1])
    tk = topk_indices(sim_v, K)
    matcher = GeometryMatcher(q_al, g_al, **g_cfg)
    Q = len(F_al['query_label'])
    s_l = np.zeros((Q, K), dtype=np.float64)
    for qi in range(Q):
        s_l[qi], _, _ = matcher.similarity(qi, tk[qi])
    s_v = np.take_along_axis(sim_v, tk, axis=1)
    alpha = float(h_cfg.get('alpha', 0.75))
    use_adapt = bool(h_cfg.get('adaptive_alpha', True))
    use_mgate = bool(h_cfg.get('margin_gate', False))
    if use_adapt or use_mgate:
        c_mat = pair_confidence(q_al.reliability, g_al.reliability[tk]) if use_adapt else np.ones((Q, K), dtype=np.float64)
        if use_mgate:
            m_gate = margin_gate_weight(s_v, h_cfg.get('margin_tau', 0.08),
                                        rank_gap=h_cfg.get('margin_rank_gap', 6),
                                        soft_width=h_cfg.get('margin_soft_width', 0.0))
            c_mat = c_mat * m_gate[:, None]
        a_use = effective_alpha(alpha, c_mat)
    else:
        a_use = alpha
    new_tk, fused = rerank_topk(s_v, s_l, tk, alpha=a_use, calibration=h_cfg.get('calibration', 'zscore_topk'))

    qlab = F_al['query_label']
    glab = F_al['gallery_label']
    vit_hit = glab[tk[:, 0]] == qlab
    hyb_hit = glab[new_tk[:, 0]] == qlab
    # Prefer queries where hybrid fixed an error, or interesting queries with top-K hits
    fixed = np.flatnonzero((~vit_hit) & hyb_hit).tolist()
    changed = np.flatnonzero(tk[:, 0] != new_tk[:, 0]).tolist()
    chosen = (fixed + [i for i in changed if i not in fixed] + list(range(Q)))[:max_examples]

    show_k = min(5, K)
    fig, axes = plt.subplots(2 * len(chosen), show_k + 1, figsize=(3.0 * (show_k + 1), 3.1 * 2 * len(chosen)), dpi=120)
    if len(chosen) == 1:
        axes = axes.reshape(2, show_k + 1)

    for idx_e, qi in enumerate(chosen):
        q_key = F_al['query_key'][qi]
        q_path = os.path.join(data_root, 'test', *q_key.split('/'))
        q_img = cv2.cvtColor(standard_view(read_image(q_path), 224, 'center_square'), cv2.COLOR_BGR2RGB)
        for row_offset, (tag, rank_row) in enumerate([('ViT Top-5', tk[qi, :show_k]),
                                                      ('Hybrid Top-5', new_tk[qi, :show_k])]):
            r = 2 * idx_e + row_offset
            ax0 = axes[r, 0]
            ax0.imshow(q_img)
            ax0.set_title('Query cls={}\n({})'.format(qlab[qi], tag), fontsize=9, fontweight='bold')
            ax0.axis('off')
            for c_i, gi in enumerate(rank_row):
                ax = axes[r, c_i + 1]
                g_key = F_al['gallery_key'][gi]
                g_path = os.path.join(data_root, 'test', *g_key.split('/'))
                g_img = cv2.cvtColor(standard_view(read_image(g_path), 224, 'center_square'), cv2.COLOR_BGR2RGB)
                ax.imshow(g_img)
                ok = glab[gi] == qlab[qi]
                for spine in ax.spines.values():
                    spine.set_edgecolor('#11aa33' if ok else '#dd2222')
                    spine.set_linewidth(3.5)
                ax.set_xticks([])
                ax.set_yticks([])
                pos_in_tk = int(np.flatnonzero(tk[qi] == gi)[0])
                ax.set_title('#{} cls={} {}\nsV={:.2f} sL={:.2f}'.format(
                    c_i + 1, glab[gi], '✓' if ok else '✗', s_v[qi, pos_in_tk], s_l[qi, pos_in_tk]),
                    fontsize=8.5, color=('#0b7a24' if ok else '#b31919'))

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    return chosen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument('--data_root', default='', help='DenseUAV root (contains test/query_drone & test/gallery_satellite)')
    ap.add_argument('--test_dir', default='', help='Alias for <data_root>/test or <data_root>')
    ap.add_argument('--gps', default='', help='Optional Dense_GPS_ALL.txt path')
    ap.add_argument('--mask_cache', default='', help='optional cache/masks/<name>; if omitted, heuristic masks are used')
    ap.add_argument('--features', default='', help='optional pytorch_result_1.mat for Top-K comparison plot')
    ap.add_argument('--geometry', default='', help='optional cache/geometry/<name> for Top-K comparison plot')
    ap.add_argument('--out', required=True, help='output directory for PNG figures and summary JSON')
    ap.add_argument('--classes', default='', help='comma-separated class folders, e.g. 002256,002260')
    ap.add_argument('--num_pairs', default=4, type=int)
    args = ap.parse_args(argv)
    if not args.data_root and args.test_dir:
        args.data_root = os.path.dirname(args.test_dir.rstrip('/\\')) if os.path.basename(args.test_dir.rstrip('/\\')) == 'test' else args.test_dir
    if not args.data_root:
        ap.error('either --data_root or --test_dir is required')

    cfg = load_config(args.config, args.overrides)
    g_cfg = geometry_config(cfg.get('geometry'))
    h_cfg = dict(cfg.get('hybrid') or {})
    q_cfg = dict(QUALITY_DEFAULTS)
    q_cfg.update(cfg.get('quality') or {})
    S = int(g_cfg['mask_size'])

    q_base = os.path.join(args.data_root, 'test', 'query_drone')
    g_base = os.path.join(args.data_root, 'test', 'gallery_satellite')
    all_classes = sorted(c for c in os.listdir(q_base)
                         if os.path.isdir(os.path.join(q_base, c)) and os.path.isdir(os.path.join(g_base, c)))
    if args.classes:
        chosen_cls = [c.strip() for c in args.classes.split(',') if c.strip()]
    else:
        step = max(1, len(all_classes) // max(1, args.num_pairs))
        chosen_cls = all_classes[::step][:args.num_pairs]

    pairs = []
    wanted_q, wanted_g = set(), set()
    for c in chosen_cls:
        q_fn, q_path = _find_first_image(os.path.join(q_base, c))
        g_fn, g_path = _find_first_image(os.path.join(g_base, c))
        qk = 'query_drone/{}/{}'.format(c, q_fn)
        gk = 'gallery_satellite/{}/{}'.format(c, g_fn)
        wanted_q.add(qk)
        wanted_g.add(gk)
        pairs.append((c, qk, q_path, gk, g_path))

    q_cache_map, q_val = _load_cached_mask_map(args.mask_cache, 'query_drone', wanted_q)
    g_cache_map, g_val = _load_cached_mask_map(args.mask_cache, 'gallery_satellite', wanted_g)

    os.makedirs(args.out, exist_ok=True)
    r_px, pa, unit = resolve_radius(g_cfg['radius'], g_cfg['radius_mode'], (S, S), g_cfg.get('gsd'))
    if g_cfg['radius_mode'] == 'normalized' and not g_cfg.get('scale_normalization', True):
        pa = 1.0

    summary = dict(out_dir=os.path.abspath(args.out), geometry=g_cfg, pairs=[])
    for cls_id, qk, q_path, gk, g_path in pairs:
        uav_bgr = standard_view(read_image(q_path), S, g_cfg['input_view'])
        sat_bgr = standard_view(read_image(g_path), S, g_cfg['input_view'])
        uav_rgb = cv2.cvtColor(uav_bgr, cv2.COLOR_BGR2RGB)
        sat_rgb = cv2.cvtColor(sat_bgr, cv2.COLOR_BGR2RGB)

        if qk in q_cache_map:
            uav_prob = q_cache_map[qk]['soft']
            uav_bin = q_cache_map[qk]['binary']
            uav_lap = q_cache_map[qk]['lap_var']
        else:
            uav_prob = heuristic_builtup_probability(uav_bgr)
            uav_bin = (uav_prob >= g_cfg['threshold']).astype(np.uint8)
            uav_lap = laplacian_variance(uav_bgr)

        if gk in g_cache_map:
            sat_prob = g_cache_map[gk]['soft']
            sat_bin = g_cache_map[gk]['binary']
            sat_lap = g_cache_map[gk]['lap_var']
        else:
            sat_prob = heuristic_builtup_probability(sat_bgr)
            sat_bin = (sat_prob >= g_cfg['threshold']).astype(np.uint8)
            sat_lap = laplacian_variance(sat_bgr)

        uav_info = analyse_mask(uav_bin, uav_prob, g_cfg, lap_var=uav_lap, validated=q_val, quality_cfg=q_cfg)
        sat_info = analyse_mask(sat_bin, sat_prob, g_cfg, lap_var=sat_lap, validated=g_val, quality_cfg=q_cfg)

        slot_u = 0 if g_cfg['anchor_mode'] == 'image_center' or uav_info['fallback'] else 1
        slot_s = 0 if g_cfg['anchor_mode'] == 'image_center' or sat_info['fallback'] else 1
        m_u = uav_prob if g_cfg['use_soft_mask'] else uav_info['mask']
        m_s = sat_prob if g_cfg['use_soft_mask'] else sat_info['mask']

        w_uav, _ = raster_descriptor(
            m_u, uav_info['anchor_xy'][slot_u], r_px, g_cfg['num_rings'], g_cfg['num_sectors'],
            weight=g_cfg['weight_function'], beta=g_cfg['beta'], supersample=g_cfg['supersample'], pixel_area=pa)
        w_sat, _ = raster_descriptor(
            m_s, sat_info['anchor_xy'][slot_s], r_px, g_cfg['num_rings'], g_cfg['num_sectors'],
            weight=g_cfg['weight_function'], beta=g_cfg['beta'], supersample=g_cfg['supersample'], pixel_area=pa)
        ca = cell_areas(g_cfg['num_rings'], g_cfg['num_sectors'], r_px, pa)
        w_uav = normalize_descriptor(w_uav, g_cfg['normalization'], ca)
        w_sat = normalize_descriptor(w_sat, g_cfg['normalization'], ca)

        fig_path = os.path.join(args.out, 'pair_{}_geometry.png'.format(cls_id))
        render_pair_figure(cls_id, uav_rgb, sat_rgb, uav_prob, sat_prob, uav_info, sat_info,
                           w_uav, w_sat, r_px, g_cfg, fig_path)
        s_best, t_best = rotation_match(w_uav, w_sat, mode=g_cfg.get('rotation_mode', 'circular_shift'))
        summary['pairs'].append(dict(
            class_id=cls_id, figure=os.path.abspath(fig_path),
            uav_key=qk, sat_key=gk,
            uav_polygons=len(uav_info['polygons']), sat_polygons=len(sat_info['polygons']),
            uav_fallback=uav_info['fallback'], sat_fallback=sat_info['fallback'],
            uav_reliability=round(float(uav_info['reliability']), 4),
            sat_reliability=round(float(sat_info['reliability']), 4),
            s_L_best=round(float(s_best), 4),
            best_shift_sectors=float(t_best),
            best_shift_deg=round(float(t_best) * (360.0 / g_cfg['num_sectors']), 1),
        ))
        print('Saved', fig_path)

    if args.features and args.geometry and os.path.isfile(args.features) and \
            os.path.isfile(os.path.join(args.geometry, 'query_drone.npz')):
        from tool.retrieval_metrics import load_vit_features
        F = load_vit_features(args.features)
        q_feats = GeometryFeatures.load(os.path.join(args.geometry, 'query_drone.npz'))
        g_feats = GeometryFeatures.load(os.path.join(args.geometry, 'gallery_satellite.npz'))
        topk_fig = os.path.join(args.out, 'topk_retrieval_comparison.png')
        chosen_q = render_topk_comparison(args.data_root, F, q_feats, g_feats, g_cfg, h_cfg, topk_fig)
        summary['topk_comparison_figure'] = os.path.abspath(topk_fig)
        summary['topk_comparison_queries'] = chosen_q
        print('Saved', topk_fig)

    sum_path = os.path.join(args.out, 'visualization_summary.json')
    with open(sum_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print('Summary written to', sum_path)
    return summary


if __name__ == '__main__':
    main()
