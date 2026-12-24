# -*- coding: utf-8 -*-
"""ViT-only baseline from cached features (pytorch_result_1.mat written by test.py).

    python scripts/evaluate_baseline.py --features <run>/pytorch_result_1.mat \
        --gps <DenseUAV>/Dense_GPS_ALL.txt --out results/baseline_<name>

Writes metrics.json (+ top1 arrays) and prints the table.  Same definitions as evaluate_gpu.py /
evaluateDistance.py (see tool/retrieval_metrics.py); nothing is tuned here.
"""
from __future__ import print_function

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tool.retrieval_metrics import (load_vit_features, parse_gps_file, positions_for_labels,  # noqa: E402
                                    evaluate_ranking, scalar_metrics, average_precision_legacy, recall_at_k)
from models.hybrid.hybrid_similarity import vit_similarity, topk_indices  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--features', required=True)
    ap.add_argument('--gps', required=True, help='Dense_GPS_ALL.txt')
    ap.add_argument('--out', default='')
    ap.add_argument('--max_rank', default=200, type=int)
    ap.add_argument('--no_ap', action='store_true', help='skip the (slow) legacy mAP')
    args = ap.parse_args(argv)

    t0 = time.time()
    F = load_vit_features(args.features)
    gps = parse_gps_file(args.gps)
    q_ll = positions_for_labels(F['query_label'], gps)
    g_ll = positions_for_labels(F['gallery_label'], gps)
    sim = vit_similarity(F['query_f'], F['gallery_f'])
    max_rank = min(args.max_rank, sim.shape[1])
    rank = topk_indices(sim, max_rank)
    res = evaluate_ranking(rank, F['query_label'], F['gallery_label'], q_ll, g_ll,
                           recall_ks=(1, 5, 10), sdm_ks=(1, 3, 5, 10), ma_thresholds=(5, 10, 20, 50, 100))
    out = scalar_metrics(res)
    k1 = int(round(len(F['gallery_label']) * 0.01))          # "Recall@top1" of evaluate_gpu.py = CMC[k1]
    if k1 + 1 <= max_rank:
        out['recall@top1pct'] = recall_at_k(rank, F['query_label'], F['gallery_label'], ks=(k1 + 1,))[k1 + 1]
    out['sdm_float64'] = {('sdm@%d' % k): v for k, v in __import__('tool.retrieval_metrics', fromlist=['x']).sdm_at_k(
        rank, q_ll, g_ll, ks=(1, 3, 5, 10), legacy_float32=False).items()}
    if not args.no_ap:
        out['mAP'] = average_precision_legacy(sim, F['query_label'], F['gallery_label'])
    out.update(n_gallery=int(sim.shape[1]), n_gallery_classes=int(len(np.unique(F['gallery_label']))),
               n_query_classes=int(len(np.unique(F['query_label']))), features=os.path.abspath(args.features),
               feature_norm_mean=float(np.linalg.norm(F['query_f'], axis=1).mean()),
               seconds=round(time.time() - t0, 1))
    print(json.dumps(out, indent=2))
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, 'metrics.json'), 'w') as f:
            json.dump(out, f, indent=2)
        np.savez_compressed(os.path.join(args.out, 'top1.npz'), top1_correct=res['top1_correct'],
                            top1_error_m=res['top1_error_m'], rank=rank[:, :100].astype(np.int32))
    return out


if __name__ == '__main__':
    main()
