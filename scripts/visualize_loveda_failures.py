# -*- coding: utf-8 -*-
"""Find and visualize real DenseUAV failure cases of SegFormer (LoveDA) masks and queries that the
reported hybrid (consistent_multi, 5 corners, alpha chosen by campus cross-validation) loses to M4.

The lost cases are picked by a fixed rule, not by hand: lost in all three campus cuts, one query per
location, largest geographic error first.

Outputs:
  - results/segformer_mask_test/loveda_mask_failure_cases.png
  - results/segformer_mask_test/loveda_m4_lost_cases.png
  - results/segformer_mask_test/loveda_failures_summary.json
  - with --report_figures: the two pictures as JPEG in report/figures
"""
from __future__ import division, print_function

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Windows consoles default to a legacy code page that cannot print Vietnamese
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tool.config import load_config  # noqa: E402
from tool.retrieval_metrics import load_vit_features, parse_gps_file, positions_for_labels, haversine_m  # noqa: E402
from models.geometry.pipeline import (  # noqa: E402
    MaskCache, GeometryFeatures, geometry_config, standard_view, read_image,
)
from models.geometry.geometric_matching import GeometryMatcher  # noqa: E402
from models.geometry.quality import DEFAULTS as QUALITY_DEFAULTS  # noqa: E402
from models.hybrid.hybrid_similarity import vit_similarity, topk_indices  # noqa: E402
from scripts.evaluate_hybrid import (  # noqa: E402
    align_dataset, hybrid_config, evaluate_vit_only, compute_topk_geometry, campus_cross_validation,
)

MASK_CACHE = 'cache/masks/segformer_loveda'
GEOM_CACHE = 'cache/geometry/segformer_loveda_a5'
OUT_DIR = 'results/segformer_mask_test'
ALPHAS = (0.70, 0.75, 0.80, 0.83, 0.85, 0.88, 0.90, 0.92, 0.95, 0.97, 1.00)


def load_masks_for_keys(view, wanted_keys):
    wanted = set(wanted_keys)
    cache = MaskCache(os.path.join(MASK_CACHE, view))
    out = {}
    for shard in cache.iter_shards():
        for i, k in enumerate(shard['keys']):
            if k in wanted:
                out[k] = shard['binary'][i]
        if len(out) >= len(wanted):
            break
    return out


def img_path_from_key(data_root, key):
    # key format: query_drone/002838/H80.JPG or gallery_satellite/002838/H80.tif
    parts = key.split('/')
    return os.path.join(data_root, 'test', *parts)


def overlay_mask(rgb, mask, color=(255, 70, 40)):
    ov = rgb.astype(np.float32).copy()
    m = mask > 0
    ov[m] = 0.45 * ov[m] + 0.55 * np.array(color, np.float32)
    return ov.astype(np.uint8)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data_root', default=os.environ.get('DENSEUAV_DATA_ROOT', ''),
                    help='Path to DenseUAV dataset root (or set DENSEUAV_DATA_ROOT)')
    ap.add_argument('--features', default='results/M4/pytorch_result_1.mat')
    ap.add_argument('--out', default=OUT_DIR)
    ap.add_argument('--report_figures', action='store_true', help='also write the JPEGs used by the report')
    args = ap.parse_args(argv)
    if not args.data_root:
        ap.error('Please pass --data_root or set DENSEUAV_DATA_ROOT.')
    data_root = args.data_root
    gps_file = os.path.join(data_root, 'Dense_GPS_ALL.txt')
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    cfg = load_config('configs/vit_lebesgue_segformer.yaml')
    g_cfg = geometry_config(cfg.get('geometry'))
    h_cfg = dict(hybrid_config(cfg.get('hybrid')), adaptive_alpha=True, margin_gate=False)
    q_cfg = dict(QUALITY_DEFAULTS)
    q_cfg.update(cfg.get('quality') or {})

    vit = load_vit_features(args.features)
    q_feats = GeometryFeatures.load(os.path.join(GEOM_CACHE, 'query_drone.npz'))
    g_feats = GeometryFeatures.load(os.path.join(GEOM_CACHE, 'gallery_satellite.npz'))
    vit, q_feats, g_feats = align_dataset(vit, q_feats, g_feats, allow_subset=False)

    gps = parse_gps_file(gps_file)
    q_ll = positions_for_labels(vit['query_label'], gps)
    g_ll = positions_for_labels(vit['gallery_label'], gps)
    q_labels = vit['query_label']
    g_labels = vit['gallery_label']
    q_keys = vit['query_key']
    g_keys = vit['gallery_key']

    # Map class + height -> gallery index
    sat_by_ch = {}
    for gi, k in enumerate(g_keys):
        parts = k.split('/')
        cls_id = parts[1]
        h = os.path.splitext(parts[2])[0]
        sat_by_ch[(cls_id, h)] = gi

    # ------------------------------------------------------------------
    # 1. Find 3 distinct LoveDA mask failure cases (UAV vs same-class Satellite)
    # ------------------------------------------------------------------
    # Case A: Severe UAV-Sat domain mismatch (UAV > 40% roof, Sat < 5% roof)
    # Case B: Missed building / near-empty mask on both or Sat fallback while UAV has buildings
    # Case C: The roof fills most of the frame (ratio > 65% on UAV or Sat), so little outline is left to match
    mismatch_cands = []
    full_frame_cands = []
    sat_empty_cands = []

    for qi, qk in enumerate(q_keys):
        parts = qk.split('/')
        cls_id, h = parts[1], os.path.splitext(parts[2])[0]
        gi = sat_by_ch.get((cls_id, h))
        if gi is None:
            continue
        ru = float(q_feats.building_ratio[qi])
        rs = float(g_feats.building_ratio[gi])
        if ru >= 0.35 and rs <= 0.05:
            mismatch_cands.append((ru - rs, qi, gi, cls_id, h, ru, rs))
        if rs == 0.0 and ru >= 0.25:
            sat_empty_cands.append((ru, qi, gi, cls_id, h, ru, rs))
        if ru >= 0.65 or rs >= 0.65:
            full_frame_cands.append((max(ru, rs), qi, gi, cls_id, h, ru, rs))

    mismatch_cands.sort(reverse=True)
    sat_empty_cands.sort(reverse=True)
    full_frame_cands.sort(reverse=True)

    # Pick 3 distinct classes for Figure 1
    chosen_mask_cases = []
    used_cls = set()
    for label, pool in [
        ('Vệ tinh bỏ sót gần hết mái', mismatch_cands),
        ('Vệ tinh không có mặt nạ (0% mái)', sat_empty_cands),
        ('Mái gần kín khung hình, còn ít đường biên', full_frame_cands),
    ]:
        for item in pool:
            cls_id = item[3]
            if cls_id not in used_cls:
                used_cls.add(cls_id)
                chosen_mask_cases.append((label, item))
                break

    # ------------------------------------------------------------------
    # 2. Find real M4 + LoveDA LOST cases (M4 right at Rank-1, Hybrid wrong)
    # ------------------------------------------------------------------
    sim_v = vit_similarity(vit['query_f'], vit['gallery_f'])
    topk_idx = topk_indices(sim_v, int(h_cfg['top_k']))
    _, _, rank0 = evaluate_vit_only(sim_v, topk_idx, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats, q_cfg)

    matcher = GeometryMatcher(
        q_feats, g_feats,
        num_rings=g_cfg['num_rings'], num_sectors=g_cfg['num_sectors'],
        weight_function=g_cfg['weight_function'], normalization=g_cfg['normalization'],
        anchor_mode=g_cfg['anchor_mode'], rotation_mode=g_cfg['rotation_mode'],
        rotation_search=g_cfg['rotation_search'], rotation_upsample=g_cfg.get('rotation_upsample', 8),
        min_valid_cell=g_cfg.get('min_valid_cell', 0.5), position_sigma=g_cfg.get('position_sigma', 0.35),
        scale_search=g_cfg['scale_search'], multi_agg=g_cfg['multi_agg'],
    )
    s_l_topk, _ = compute_topk_geometry(matcher, topk_idx)
    cv, ranks = campus_cross_validation(
        sim_v, topk_idx, s_l_topk, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats, g_cfg, h_cfg, q_cfg,
        alphas=ALPHAS, reference=False)
    hit0 = (g_labels[rank0[:, 0]] == q_labels)
    cuts = list(cv['pairings'])
    hits = np.stack([g_labels[ranks[c][:, 0]] == q_labels for c in cuts])
    lost_qs = np.flatnonzero(hit0 & ~hits.any(axis=0))
    gained_qs = np.flatnonzero(~hit0 & hits.all(axis=0))
    rank_h = ranks[cuts[0]]
    print('Lost in all three campus cuts: {} | gained in all three: {} | per cut {}'.format(
        len(lost_qs), len(gained_qs), [(c, r['gained'], r['lost']) for c, r in cv['pairings'].items()]))

    lost_records = []
    for qi in lost_qs:
        gt_gi = int(rank0[qi, 0])
        wr_gi = int(rank_h[qi, 0])
        err_m = float(haversine_m(q_ll[qi, 0], q_ll[qi, 1], g_ll[wr_gi, 0], g_ll[wr_gi, 1]))
        # find s_L for gt and wrong in topk
        tk = topk_idx[qi]
        pos_gt = np.where(tk == gt_gi)[0]
        pos_wr = np.where(tk == wr_gi)[0]
        sl_gt = float(s_l_topk[qi, pos_gt[0]]) if len(pos_gt) else float('nan')
        sl_wr = float(s_l_topk[qi, pos_wr[0]]) if len(pos_wr) else float('nan')
        sv_gt = float(sim_v[qi, gt_gi])
        sv_wr = float(sim_v[qi, wr_gi])
        lost_records.append(dict(
            qi=int(qi), q_key=q_keys[qi], q_cls=str(q_labels[qi]),
            gt_gi=gt_gi, gt_key=g_keys[gt_gi],
            wr_gi=wr_gi, wr_key=g_keys[wr_gi], wr_cls=str(g_labels[wr_gi]),
            err_m=err_m, sv_gt=sv_gt, sv_wr=sv_wr, sl_gt=sl_gt, sl_wr=sl_wr,
            ru=float(q_feats.building_ratio[qi]),
            r_gt=float(g_feats.building_ratio[gt_gi]),
            r_wr=float(g_feats.building_ratio[wr_gi]),
        ))
    # Sort lost cases by distance error descending (pick 3 distinct query classes with clear error)
    lost_records.sort(key=lambda d: -d['err_m'])
    chosen_lost = []
    seen_qcls = set()
    for d in lost_records:
        if d['q_cls'] not in seen_qcls:
            seen_qcls.add(d['q_cls'])
            chosen_lost.append(d)
        if len(chosen_lost) >= 3:
            break

    # Collect all mask keys we need
    need_q = [item[1] for _, item in chosen_mask_cases] + [d['qi'] for d in chosen_lost]
    need_g = [item[2] for _, item in chosen_mask_cases] + [d['gt_gi'] for d in chosen_lost] + [d['wr_gi'] for d in chosen_lost]
    q_mask_map = load_masks_for_keys('query_drone', [q_keys[i] for i in set(need_q)])
    g_mask_map = load_masks_for_keys('gallery_satellite', [g_keys[i] for i in set(need_g)])

    # ------------------------------------------------------------------
    # Render Figure 1: Mask Failure Modes (3 rows x 4 cols)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(len(chosen_mask_cases), 4, figsize=(16.5, 4.2 * len(chosen_mask_cases)), dpi=140)
    if len(chosen_mask_cases) == 1:
        axes = axes[None, :]

    mask_case_summary = []
    for r, (desc, (_, qi, gi, cls_id, h, ru, rs)) in enumerate(chosen_mask_cases):
        qk, gk = q_keys[qi], g_keys[gi]
        uav_rgb = standard_view(read_image(img_path_from_key(data_root, qk)), 256, 'center_square')[:, :, ::-1]
        sat_rgb = standard_view(read_image(img_path_from_key(data_root, gk)), 256, 'center_square')[:, :, ::-1]
        mu = q_mask_map[qk]
        ms = g_mask_map[gk]

        axes[r, 0].imshow(uav_rgb)
        axes[r, 0].set_title('Vị trí {} ({}) – ảnh UAV'.format(cls_id, h), fontsize=9.5, fontweight='bold')
        axes[r, 1].imshow(overlay_mask(uav_rgb, mu))
        axes[r, 1].set_title('UAV + mặt nạ LoveDA (mái {:.1f}%)'.format(ru * 100), fontsize=9.5)
        axes[r, 2].imshow(sat_rgb)
        axes[r, 2].set_title('Ảnh vệ tinh (cùng vị trí)', fontsize=9.5, fontweight='bold')
        axes[r, 3].imshow(overlay_mask(sat_rgb, ms))
        axes[r, 3].set_title('Vệ tinh + mặt nạ LoveDA (mái {:.1f}%)'.format(rs * 100), fontsize=9.5)
        for c in range(4):
            axes[r, c].axis('off')
        axes[r, 0].set_ylabel(desc, fontsize=9)
        # Add clean row banner on top-left
        axes[r, 0].text(4, 16, desc, color='yellow', fontsize=8.5, fontweight='bold',
                        bbox=dict(facecolor='black', alpha=0.7, pad=2))
        mask_case_summary.append(dict(type=desc, cls=cls_id, height=h, uav_key=qk, sat_key=gk,
                                      uav_ratio_pct=round(ru * 100, 1), sat_ratio_pct=round(rs * 100, 1)))

    fig.tight_layout()
    fig1_path = os.path.join(out_dir, 'loveda_mask_failure_cases.png')
    fig.savefig(fig1_path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', fig1_path)

    # ------------------------------------------------------------------
    # Render Figure 2: Real M4 + LoveDA LOST Cases (3 rows x 3 cols)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(len(chosen_lost), 3, figsize=(14.5, 4.5 * len(chosen_lost)), dpi=140)
    if len(chosen_lost) == 1:
        axes = axes[None, :]

    for r, d in enumerate(chosen_lost):
        uav_rgb = standard_view(read_image(img_path_from_key(data_root, d['q_key'])), 256, 'center_square')[:, :, ::-1]
        gt_rgb = standard_view(read_image(img_path_from_key(data_root, d['gt_key'])), 256, 'center_square')[:, :, ::-1]
        wr_rgb = standard_view(read_image(img_path_from_key(data_root, d['wr_key'])), 256, 'center_square')[:, :, ::-1]
        mu = q_mask_map[d['q_key']]
        mgt = g_mask_map[d['gt_key']]
        mwr = g_mask_map[d['wr_key']]

        axes[r, 0].imshow(overlay_mask(uav_rgb, mu))
        axes[r, 0].set_title('Truy vấn UAV {} (mái {:.1f}%)'.format(d['q_key'].replace('query_drone/', ''), d['ru'] * 100),
                             fontsize=9.5, fontweight='bold')
        axes[r, 1].imshow(overlay_mask(gt_rgb, mgt, color=(40, 210, 80)))
        axes[r, 1].set_title('M4 hạng 1: ĐÚNG (vị trí {})\n$s_V$={:.3f} | $s_L$={:.3f} | mái {:.1f}%'.format(
            d['q_cls'], d['sv_gt'], d['sl_gt'], d['r_gt'] * 100), fontsize=9.2, color='#007722', fontweight='bold')
        axes[r, 2].imshow(overlay_mask(wr_rgb, mwr, color=(255, 60, 40)))
        axes[r, 2].set_title('Hệ lai hạng 1: SAI (vị trí {}, lệch {:.0f} m)\n$s_V$={:.3f} | $s_L$={:.3f} | mái {:.1f}%'.format(
            d['wr_cls'], d['err_m'], d['sv_wr'], d['sl_wr'], d['r_wr'] * 100),
            fontsize=9.2, color='#bb1111', fontweight='bold')
        for c in range(3):
            axes[r, c].axis('off')

    fig.tight_layout()
    fig2_path = os.path.join(out_dir, 'loveda_m4_lost_cases.png')
    fig.savefig(fig2_path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', fig2_path)

    summary = dict(
        protocol='campus cross-validation, lost / gained in all three 2+2 cuts',
        per_cut={c: dict(gained=r['gained'], lost=r['lost']) for c, r in cv['pairings'].items()},
        lost_in_all_cuts=lost_records, gained_in_all_cuts=[q_keys[i] for i in gained_qs],
        mask_failure_cases=mask_case_summary,
        lost_cases_shown=[d['q_key'] for d in chosen_lost],
    )
    if args.report_figures:
        for path in (fig1_path, fig2_path):
            name = os.path.splitext(os.path.basename(path))[0] + '.jpg'
            Image.open(path).convert('RGB').save(os.path.join(ROOT, 'report', 'figures', name), quality=90)
    sum_path = os.path.join(out_dir, 'loveda_failures_summary.json')
    with open(sum_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print('Saved:', sum_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
