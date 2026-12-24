# -*- coding: utf-8 -*-
"""Re-compute the visual-channel metrics from the feature files and test the pairs of models.

Independent of compute_report_metrics.py (it ranks the full gallery with a plain argsort), so the two
JSON files must agree.  Also attaches the training-time table of M1-M4 exported from Drive.
Models whose feature file is not on this machine are skipped.

Usage:
    python report/scripts/verify_unified_metrics.py --data_root <DenseUAV_root> --m0_features <M0.mat>

Writes results/report_metrics_unified_verified.json.  Latency: report/scripts/measure_online_latency.py.
"""
from __future__ import division, print_function

import argparse
import csv
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np

# Windows consoles default to a legacy code page that cannot print Vietnamese
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tool.retrieval_metrics import (  # noqa: E402
    load_vit_features, parse_gps_file, positions_for_labels,
    evaluate_ranking, haversine_m, mcnemar, average_precision_legacy,
)
from models.hybrid.hybrid_similarity import vit_similarity  # noqa: E402


def eval_visual_mat(mat_path, gps):
    vit = load_vit_features(mat_path)
    ql, gl = vit['query_label'], vit['gallery_label']
    q_ll = positions_for_labels(ql, gps)
    g_ll = positions_for_labels(gl, gps)
    sim_v = vit_similarity(vit['query_f'], vit['gallery_f'])
    rank = np.argsort(-sim_v, axis=1)
    m = evaluate_ranking(rank, ql, gl, q_ll, g_ll)
    m['mAP'] = float(average_precision_legacy(sim_v, ql, gl))
    hit1 = (gl[rank[:, 0]] == ql)
    dists = haversine_m(q_ll[:, 0], q_ll[:, 1], g_ll[rank[:, 0], 0], g_ll[rank[:, 0], 1])
    hit20 = (dists <= 20.0)
    return m, hit1, hit20


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_root', default=os.environ.get('DENSEUAV_DATA_ROOT', ''),
                    help='Path to DenseUAV root (contains Dense_GPS_ALL.txt)')
    ap.add_argument('--m4_features', default=os.path.join(ROOT, 'results', 'M4', 'pytorch_result_1.mat'))
    ap.add_argument('--m0_features', default=os.environ.get('DENSEUAV_M0_MAT', ''))
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'report_metrics_unified_verified.json'))
    args = ap.parse_args(argv)
    if not args.data_root:
        ap.error('Please pass --data_root or set DENSEUAV_DATA_ROOT.')

    t0 = time.time()
    gps = parse_gps_file(os.path.join(args.data_root, 'Dense_GPS_ALL.txt'))
    result, models, hits1, hits20 = OrderedDict(), OrderedDict(), {}, {}
    for name, path in [
        ('M0', args.m0_features),
        ('M1', os.path.join(ROOT, 'results', 'M1_vitb_global', 'pytorch_result_1.mat')),
        ('M2', os.path.join(ROOT, 'results', 'M2_vitb_fsra_b2', 'pytorch_result_1.mat')),
        ('M3', os.path.join(ROOT, 'results', 'M3_vitb_rdr_b2_nocont', 'pytorch_result_1.mat')),
        ('M4', args.m4_features),
    ]:
        if not (path and os.path.isfile(path)):
            print('  {}: no feature file on this machine, skipped'.format(name))
            continue
        m, hits1[name], hits20[name] = eval_visual_mat(path, gps)
        models[name] = m
        print('  {} | R@1={:.2f}% | mAP={:.2f}% | SDM@1={:.2f}% | MA@20m={:.2f}% | Err={:.2f}m'.format(
            name, m['recall@1'] * 100, m['mAP'] * 100, m['sdm@1'] * 100, m['ma@20m'] * 100, m['mean_error_m']), flush=True)

    pairs = OrderedDict()
    for a, b in [('M1', 'M2'), ('M1', 'M3'), ('M2', 'M3'), ('M0', 'M4'), ('M1', 'M4'), ('M2', 'M4'), ('M3', 'M4')]:
        if a in hits1 and b in hits1:
            pairs['{}_vs_{}'.format(b, a)] = dict(top1=mcnemar(hits1[a], hits1[b]), ma20m=mcnemar(hits20[a], hits20[b]))
            print('  {} vs {}: {}'.format(b, a, pairs['{}_vs_{}'.format(b, a)]))

    drive = os.path.join(ROOT, 'results', 'drive_comparison')
    if os.path.isfile(os.path.join(drive, 'comparison.csv')):
        with open(os.path.join(drive, 'comparison.csv'), encoding='utf-8') as f:
            result['drive_comparison_csv'] = list(csv.DictReader(f))
    if os.path.isfile(os.path.join(drive, 'paired_tests.json')):
        with open(os.path.join(drive, 'paired_tests.json'), encoding='utf-8') as f:
            result['drive_paired_tests_vs_M1'] = json.load(f)
    result.update(visual_verified=models, mcnemar_pairs=pairs)

    def _json_default(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        return str(obj)
    # Serialize first so a failure never leaves a truncated file behind
    payload = json.dumps(result, indent=2, ensure_ascii=False, default=_json_default)
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write(payload)
    print('DONE in {:.1f}s -> {}'.format(time.time() - t0, args.out), flush=True)


if __name__ == '__main__':
    main()
