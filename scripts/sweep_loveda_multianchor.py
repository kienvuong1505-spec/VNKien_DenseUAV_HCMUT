# -*- coding: utf-8 -*-
"""Fast sweep of multi_anchor + multi_scale + margin_gate on M4 + SegFormer (LoveDA).

Precomputes s_L on Top-20 once per geometry setting, then sweeps alpha in [0.85, 0.98]
and margin_tau.  Exploratory only: the sweep reads test labels, so nothing here is a reported result
(see scripts/evaluate_consistent_multi_across_vits.py for the campus cross-validated numbers).
"""
from __future__ import division, print_function

import argparse
import json
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tool.config import load_config  # noqa: E402
from tool.retrieval_metrics import load_vit_features, parse_gps_file, positions_for_labels, mcnemar  # noqa: E402
from models.geometry.pipeline import GeometryFeatures, geometry_config  # noqa: E402
from models.geometry.geometric_matching import GeometryMatcher  # noqa: E402
from models.geometry.quality import DEFAULTS as QUALITY_DEFAULTS  # noqa: E402
from models.hybrid.hybrid_similarity import vit_similarity, topk_indices  # noqa: E402
from scripts.evaluate_hybrid import (  # noqa: E402
    align_dataset, hybrid_config, evaluate_vit_only, evaluate_hybrid_config, compute_topk_geometry,
)


def fmt_row(name, m, base_r1, mc=None):
    r1 = m['recall@1'] * 100.0
    r5 = m['recall@5'] * 100.0
    sdm1 = m['sdm@1'] * 100.0
    ma20 = m['ma@20m'] * 100.0
    err = m['mean_error_m']
    dr1 = r1 - base_r1
    wl = '{}/{} (p={:.3f})'.format(mc['b_only'], mc['a_only'], mc['p_value']) if mc else '—'
    return '| {} | {:.2f} | {:+.2f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {} |'.format(
        name, r1, dr1, r5, sdm1, ma20, err, wl)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data_root', default=os.environ.get('DENSEUAV_DATA_ROOT', ''),
                    help='Path to DenseUAV dataset root (or set DENSEUAV_DATA_ROOT)')
    ap.add_argument('--features', default='results/M4/pytorch_result_1.mat')
    ap.add_argument('--geom_cache', default='cache/geometry/segformer_loveda')
    args = ap.parse_args(argv)
    if not args.data_root:
        ap.error('Please pass --data_root or set DENSEUAV_DATA_ROOT.')
    t0 = time.time()
    cfg = load_config('configs/vit_lebesgue_segformer.yaml')
    g_base = geometry_config(cfg.get('geometry'))
    h_base = hybrid_config(cfg.get('hybrid'))
    q_cfg = dict(QUALITY_DEFAULTS)
    q_cfg.update(cfg.get('quality') or {})

    vit = load_vit_features(args.features)
    q_feats = GeometryFeatures.load(os.path.join(args.geom_cache, 'query_drone.npz'))
    g_feats = GeometryFeatures.load(os.path.join(args.geom_cache, 'gallery_satellite.npz'))
    vit, q_feats, g_feats = align_dataset(vit, q_feats, g_feats, allow_subset=False)

    gps = parse_gps_file(os.path.join(args.data_root, 'Dense_GPS_ALL.txt'))
    q_ll = positions_for_labels(vit['query_label'], gps)
    g_ll = positions_for_labels(vit['gallery_label'], gps)
    q_labels = vit['query_label']
    g_labels = vit['gallery_label']

    sim_v = vit_similarity(vit['query_f'], vit['gallery_f'])
    topk_idx = topk_indices(sim_v, int(h_base['top_k']))

    m0, res0, rank0 = evaluate_vit_only(sim_v, topk_idx, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats, q_cfg)
    base_r1 = m0['recall@1'] * 100.0
    hit0 = (g_labels[rank0[:, 0]] == q_labels)

    print('| Config | R@1 (%) | ΔR@1 | R@5 (%) | SDM@1 (%) | MA@20m (%) | Mean Err (m) | Gained/Lost (p) |')
    print('|---|---:|---:|---:|---:|---:|---:|---|')
    print(fmt_row('A0: M4 Visual baseline', m0, base_r1))

    all_rows = []
    geom_variants = [
        ('multi_circ_ms', dict(anchor_mode='multi_anchor', rotation_mode='circular_shift', scale_search=True)),
        ('multi_circ_1s', dict(anchor_mode='multi_anchor', rotation_mode='circular_shift', scale_search=False)),
        ('center_circ_ms', dict(anchor_mode='image_center', rotation_mode='circular_shift', scale_search=True)),
    ]

    alphas = [0.85, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98]
    taus = [None, 0.05, 0.08, 0.12]

    best = None
    for gname, g_ov in geom_variants:
        gc = dict(g_base)
        gc.update(g_ov)
        matcher = GeometryMatcher(
            q_feats, g_feats,
            num_rings=gc['num_rings'], num_sectors=gc['num_sectors'],
            weight_function=gc['weight_function'], normalization=gc['normalization'],
            anchor_mode=gc['anchor_mode'], rotation_mode=gc['rotation_mode'],
            rotation_search=gc['rotation_search'], rotation_upsample=gc.get('rotation_upsample', 8),
            min_valid_cell=gc.get('min_valid_cell', 0.5), position_sigma=gc.get('position_sigma', 0.35),
            scale_search=gc['scale_search'],
        )
        s_l_topk, _ = compute_topk_geometry(matcher, topk_idx)
        pre = dict(matcher=matcher, topk_idx=topk_idx, s_l_topk=s_l_topk)

        for tau in taus:
            for a in alphas:
                hc = dict(h_base)
                hc['alpha'] = a
                hc['adaptive_alpha'] = True
                if tau is None:
                    hc['margin_gate'] = False
                else:
                    hc['margin_gate'] = True
                    hc['margin_tau'] = tau
                m, res, rank = evaluate_hybrid_config(
                    sim_v, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats, gc, hc, q_cfg, precomputed=pre)
                mc = mcnemar(hit0, g_labels[rank[:, 0]] == q_labels)
                tag = '{} | a={:.2f} | {}'.format(gname, a, 'no_gate' if tau is None else 'tau={:.2f}'.format(tau))
                rec = dict(tag=tag, gname=gname, alpha=a, tau=tau,
                           r1=m['recall@1'] * 100.0, dr1=m['recall@1'] * 100.0 - base_r1,
                           r5=m['recall@5'] * 100.0, sdm1=m['sdm@1'] * 100.0, ma20=m['ma@20m'] * 100.0,
                           mean_err=m['mean_error_m'], mcnemar=mc, metrics=m)
                all_rows.append(rec)
                if best is None or (rec['r1'], -rec['mean_err']) > (best['r1'], -best['mean_err']):
                    best = rec

    # Print top 15 configs sorted by R@1 desc, Mean Err asc
    top_rows = sorted(all_rows, key=lambda r: (-round(r['r1'], 4), r['mean_err']))[:15]
    for r in top_rows:
        print(fmt_row(r['tag'], r['metrics'], base_r1, r['mcnemar']))

    # Also print a clean alpha sweep for multi_circ_ms (no_gate and tau=0.08)
    print('\n### Alpha Sweep: multi_anchor + multi_scale + circular_shift (no_gate)')
    print('| Config | R@1 (%) | ΔR@1 | R@5 (%) | SDM@1 (%) | MA@20m (%) | Mean Err (m) | Gained/Lost (p) |')
    print('|---|---:|---:|---:|---:|---:|---:|---|')
    for r in [x for x in all_rows if x['gname'] == 'multi_circ_ms' and x['tau'] is None]:
        print(fmt_row(r['tag'], r['metrics'], base_r1, r['mcnemar']))

    print('\n### Alpha Sweep: multi_anchor + multi_scale + circular_shift + margin_gate (tau=0.08)')
    print('| Config | R@1 (%) | ΔR@1 | R@5 (%) | SDM@1 (%) | MA@20m (%) | Mean Err (m) | Gained/Lost (p) |')
    print('|---|---:|---:|---:|---:|---:|---:|---|')
    for r in [x for x in all_rows if x['gname'] == 'multi_circ_ms' and x['tau'] == 0.08]:
        print(fmt_row(r['tag'], r['metrics'], base_r1, r['mcnemar']))

    os.makedirs('results/M4_lebesgue_loveda', exist_ok=True)
    out_json = 'results/M4_lebesgue_loveda/multianchor_sweep.json'
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(dict(baseline=m0, best=best, top15=top_rows), f, indent=2)
    print('\nDone in {:.1f}s. Best: {} -> R@1={:.2f}% ({:+.2f}%), Mean Err={:.2f}m. Saved {}'.format(
        time.time() - t0, best['tag'], best['r1'], best['dr1'], best['mean_err'], out_json))


if __name__ == '__main__':
    main()
