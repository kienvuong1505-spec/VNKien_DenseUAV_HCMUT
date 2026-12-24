# -*- coding: utf-8 -*-
"""Collect the metrics written by the ORIGINAL evaluators into metrics.json (+ plots).

Run inside / point to an experiment directory after:
    python test.py ...            -> pytorch_result_1.mat
    python evaluate_gpu.py        -> results.txt            (Recall@1/5/10, AP)
    python evaluateDistance.py    -> SDM@K(1,100).json, MA@K(1,100)

Official numbers are copied from those files (evaluators unchanged).  This script
additionally computes, from the same .mat file and the same Haversine formula
(evaluateDistance.latlog2meter), the mean / median top-1 positioning error in
metres, and re-computes R@K and MA@K as a cross-check of the parsing.

MA@K (repo definition): fraction of queries whose TOP-1 retrieved satellite image
is less than K METRES from the query GPS (K is a distance, not a retrieval rank).

All metrics in metrics.json are percentages, except errors (metres).

usage: python tool/export_metrics.py --exp_dir <dir> --root_dir <DenseUAV root> [--checkpoint ckpt]
"""
from __future__ import print_function

import argparse
import csv
import json
import math
import os
import re
import sys
import time

import numpy as np

SDM_KS = [1, 3, 5, 10]
MA_MS = [1, 5, 10, 20, 50, 100]
R_KS = [1, 5, 10]


def latlog2meter(lata, loga, latb, logb):
    """Exact copy of evaluateDistance.latlog2meter."""
    EARTH_RADIUS = 6378.137
    PI = math.pi
    lat_a = lata * PI / 180
    lat_b = latb * PI / 180
    a = lat_a - lat_b
    b = loga * PI / 180 - logb * PI / 180
    dis = 2 * math.asin(math.sqrt(math.pow(math.sin(a / 2), 2) +
                                  math.cos(lat_a) * math.cos(lat_b) * math.pow(math.sin(b / 2), 2)))
    return EARTH_RADIUS * dis * 1000


def read_gps_all(path):
    """Same parsing as evaluateDistance.py: folder name -> [E (lon), N (lat)]."""
    cfg = {}
    with open(path, 'r') as f:
        for line in f:
            t = line.split(" ")
            if len(t) < 3:
                continue
            cfg[t[0].replace('\\', '/').split("/")[-2]] = [float(t[1].split("E")[-1]), float(t[2].split("N")[-1])]
    return cfg


def parse_results_txt(path):
    txt = open(path).read()
    out = {}
    for key, name in (('Recall@1', 'R@1'), ('Recall@5', 'R@5'), ('Recall@10', 'R@10'),
                      ('Recall@top1', 'R@top1%'), ('AP', 'AP')):
        m = re.search(r'(?<![\w@]){}:([0-9.]+)'.format(re.escape(key)), txt)
        out[name] = float(m.group(1)) if m else None
    return out, txt.strip()


def load_mat(path):
    import scipy.io
    r = scipy.io.loadmat(path)

    def strings(a):
        a = np.asarray(a)
        if a.dtype.kind in ('U', 'S'):
            return [str(x).strip() for x in a.reshape(-1)]
        return [str(np.asarray(x).reshape(-1)[0]).strip() for x in a.reshape(-1)]

    return dict(qf=r['query_f'].astype(np.float32), ql=np.asarray(r['query_label']).reshape(-1),
                gf=r['gallery_f'].astype(np.float32), gl=np.asarray(r['gallery_label']).reshape(-1),
                qp=strings(r['query_path']), gp=strings(r['gallery_path']))


def recompute(mat, gps, chunk=256):
    """Top-1 error (m) + R@K exactly like evaluate_gpu.py / evaluateDistance.py (argsort, descending)."""
    qf, gf, ql, gl = mat['qf'], mat['gf'], mat['ql'], mat['gl']
    nq = qf.shape[0]
    first_good = np.zeros(nq, dtype=np.int64)
    top1 = np.zeros(nq, dtype=np.int64)
    junk = np.argwhere(gl == -1).reshape(-1)
    for s in range(0, nq, chunk):
        sc = qf[s:s + chunk] @ gf.T
        for r in range(sc.shape[0]):
            index = np.argsort(sc[r])[::-1]
            if junk.size:
                index = index[np.isin(index, junk, invert=True)]
            top1[s + r] = index[0]
            good = np.flatnonzero(gl[index] == ql[s + r])
            first_good[s + r] = good[0] if good.size else 10 ** 9
    key = lambda p: p.replace('\\', '/').split('/')[-2]
    err = np.zeros(nq, dtype=np.float64)
    for i in range(nq):
        q = gps[key(mat['qp'][i])]
        g = gps[key(mat['gp'][top1[i]])]
        err[i] = latlog2meter(q[1], q[0], g[1], g[0])
    return first_good, top1, err


def pct(x):
    return None if x is None else round(100.0 * float(x), 4)


def make_plots(exp_dir, sdm, ma, err, train_csv):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        print('[export_metrics] matplotlib unavailable, no plots: {}'.format(e))
        return []
    files = []
    if sdm or ma:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        if sdm:
            ks = sorted(int(k) for k in sdm)
            ax[0].plot(ks, [100 * sdm[str(k)] for k in ks], lw=2)
            ax[0].set_xscale('log')
            ax[0].set_xlabel('K (retrieved images)')
            ax[0].set_ylabel('SDM@K (%)')
            ax[0].set_title('SDM@K')
            ax[0].grid(alpha=.3)
        if ma:
            ms = sorted(int(k) for k in ma)
            ax[1].plot(ms, [100 * ma[str(m)] for m in ms], lw=2, color='tab:green')
            ax[1].set_xlabel('distance threshold K (metres)')
            ax[1].set_ylabel('MA@K (%)')
            ax[1].set_title('MA@K = top-1 error < K m')
            ax[1].grid(alpha=.3)
        fig.tight_layout()
        p = os.path.join(exp_dir, 'plot_sdm_ma.png')
        fig.savefig(p, dpi=120)
        plt.close(fig)
        files.append(p)
    if err is not None and len(err):
        fig, ax = plt.subplots(figsize=(5.5, 4))
        xs = np.sort(err)
        ax.plot(xs, 100 * np.arange(1, len(xs) + 1) / len(xs), lw=2)
        ax.set_xlim(0, max(200, float(np.percentile(xs, 95))))
        ax.set_xlabel('top-1 positioning error (m)')
        ax.set_ylabel('queries (%)')
        ax.set_title('Error CDF (mean {:.1f} m, median {:.1f} m)'.format(err.mean(), np.median(err)))
        ax.grid(alpha=.3)
        fig.tight_layout()
        p = os.path.join(exp_dir, 'plot_error_cdf.png')
        fig.savefig(p, dpi=120)
        plt.close(fig)
        files.append(p)
    if train_csv and os.path.isfile(train_csv):
        with open(train_csv, newline='') as f:
            rows = list(csv.DictReader(f))
        if rows:
            ep = [int(r['epoch']) for r in rows]

            def col(name):
                v = [r.get(name, '') for r in rows]
                return [float(x) if x not in ('', None) else np.nan for x in v]

            fig, ax = plt.subplots(1, 2, figsize=(11, 4))
            for name in ('loss', 'cls_loss', 'triplet_loss', 'kl_loss'):
                ax[0].plot(ep, col(name), label=name)
            ax[0].set_xlabel('epoch')
            ax[0].set_ylabel('loss')
            ax[0].set_title('training losses')
            ax[0].legend()
            ax[0].grid(alpha=.3)
            ax[1].plot(ep, col('cont_loss'), label='L_cont (raw)')
            ax[1].plot(ep, col('cont_loss_weighted'), label='lambda * L_cont')
            ax[1].set_xlabel('epoch')
            ax[1].set_title('Geographic continuity loss')
            ax2 = ax[1].twinx()
            ax2.plot(ep, col('pairs_per_batch_mean'), 'k--', alpha=.5, label='pairs / batch (right axis)')
            ax2.set_ylabel('neighbour pairs per batch')
            h1, l1 = ax[1].get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax[1].legend(h1 + h2, l1 + l2, loc='upper right')
            ax[1].grid(alpha=.3)
            fig.tight_layout()
            p = os.path.join(exp_dir, 'plot_loss.png')
            fig.savefig(p, dpi=120)
            plt.close(fig)
            files.append(p)
    return files


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_dir', default='.', type=str)
    ap.add_argument('--root_dir', required=True, type=str, help='DenseUAV root with Dense_GPS_ALL.txt')
    ap.add_argument('--checkpoint', default='', type=str)
    ap.add_argument('--exp', default='', type=str)
    ap.add_argument('--mode', default='1', type=str)
    ap.add_argument('--smoke', action='store_true', help='write smoke_check.json (NOT results)')
    a = ap.parse_args(argv)

    d = a.exp_dir
    res_txt = os.path.join(d, 'results.txt')
    sdm_json = os.path.join(d, 'SDM@K(1,100).json')
    ma_json = os.path.join(d, 'MA@K(1,100)')
    mat_path = os.path.join(d, 'pytorch_result_{}.mat'.format(a.mode))
    missing = [p for p in (res_txt, sdm_json, ma_json, mat_path) if not os.path.isfile(p)]
    if missing:
        print('[export_metrics] missing evaluator outputs: {}'.format(missing))
        return 1

    recall, recall_raw = parse_results_txt(res_txt)
    sdm = json.load(open(sdm_json))
    ma = json.load(open(ma_json))
    gps = read_gps_all(os.path.join(a.root_dir, 'Dense_GPS_ALL.txt'))
    mat = load_mat(mat_path)
    first_good, top1, err = recompute(mat, gps)
    nq = len(err)

    # cross-checks against the original evaluators
    r_re = {'R@{}'.format(k): pct((first_good < k).mean()) for k in R_KS}
    ma_re = {str(m): float((err < m).mean()) for m in range(1, 101)}
    ma_diff = max(abs(ma_re[k] - float(ma[k])) for k in ma_re if k in ma)
    r_diff = max(abs(r_re['R@{}'.format(k)] - recall['R@{}'.format(k)]) for k in R_KS
                 if recall['R@{}'.format(k)] is not None)
    cross_ok = ma_diff < 2.0 / nq + 1e-9 and r_diff < 0.01 + 100.0 / nq

    cfg = {}
    for name in ('config.json', 'opts.yaml'):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            if name.endswith('.json'):
                cfg = json.load(open(p))
            else:
                import yaml
                cfg = yaml.load(open(p), Loader=yaml.FullLoader)
            break
    keep = ['exp', 'backbone', 'head', 'head_pool', 'lambda_cont', 'geo_radius', 'geo_L', 'geo_min_dist',
            'sampler_resolved', 'geo_batch_ratio', 'batchsize', 'accum_steps', 'lr', 'lr_milestones',
            'num_epochs', 'seed', 'droprate', 'rr', 'ra', 're', 'cj', 'cls_loss', 'feature_loss', 'kl_loss',
            'h', 'w', 'num_bottleneck', 'freeze_backbone_epochs', 'load_from', 'sah_beta_init']
    cfg_small = {k: cfg.get(k) for k in keep if k in cfg}
    state = {}
    sp = os.path.join(d, 'train_state.json')
    if os.path.isfile(sp):
        state = json.load(open(sp))

    metrics = dict(
        exp=a.exp or cfg.get('exp') or os.path.basename(os.path.abspath(d)),
        run_dir=os.path.abspath(d), checkpoint=a.checkpoint or None,
        evaluated_at=time.strftime('%Y-%m-%d %H:%M:%S'),
        is_smoke_test=bool(a.smoke), n_query=int(nq), n_gallery=int(mat['gf'].shape[0]),
        embedding_dim=int(mat['qf'].shape[1]),
        recall={k: recall[k] for k in ('R@1', 'R@5', 'R@10', 'R@top1%', 'AP')},
        sdm={'SDM@{}'.format(k): pct(sdm[str(k)]) for k in SDM_KS},
        ma={'MA@{}m'.format(m): pct(ma[str(m)]) for m in MA_MS},
        error_m=dict(mean=round(float(err.mean()), 3), median=round(float(np.median(err)), 3),
                     p75=round(float(np.percentile(err, 75)), 3), p90=round(float(np.percentile(err, 90)), 3),
                     max=round(float(err.max()), 3)),
        crosscheck=dict(recall_recomputed=r_re, max_abs_diff_recall_pct=round(r_diff, 4),
                        max_abs_diff_MA=round(ma_diff, 6), ok=bool(cross_ok)),
        train=dict(last_completed_epoch=state.get('last_completed_epoch'), num_epochs=state.get('num_epochs'),
                   status=state.get('status'), best_train_loss=state.get('best_loss')),
        config=cfg_small,
        sources=dict(recall='evaluate_gpu.py -> results.txt: ' + recall_raw,
                     sdm='evaluateDistance.py -> SDM@K(1,100).json', ma='evaluateDistance.py -> MA@K(1,100)',
                     error_m='tool/export_metrics.py (top-1 Haversine, same formula as evaluateDistance.py)'),
        notes=['All metrics in percent; error_m in metres.',
               'MA@Km = % of queries whose top-1 retrieved image is < K metres away (distance, not rank).',
               'A short Colab run (e.g. 20 epochs) is NOT directly comparable with the 120-epoch DenseUAV benchmark.'])
    if not cross_ok:
        metrics['notes'].append('WARNING: recomputed R@K/MA@K differ from the evaluator outputs - check the files.')
        print('[export_metrics][WARN] cross-check failed: recall diff {:.4f} MA diff {:.6f}'.format(r_diff, ma_diff))

    out_name = 'smoke_check_NOT_RESULTS.json' if a.smoke else 'metrics.json'
    with open(os.path.join(d, out_name), 'w') as f:
        json.dump(metrics, f, indent=2)
    plots = [] if a.smoke else make_plots(d, sdm, ma, err, os.path.join(d, 'train_log.csv'))
    if not a.smoke:
        np.save(os.path.join(d, 'top1_error_m.npy'), err.astype(np.float32))

    flat = flatten(metrics)
    print('[export_metrics] {} -> {}'.format(d, out_name))
    print('  R@1 {R@1} R@5 {R@5} R@10 {R@10} | SDM@1 {SDM@1} @3 {SDM@3} @5 {SDM@5} @10 {SDM@10}'.format(**flat))
    print('  MA@1m {MA@1m} @5m {MA@5m} @10m {MA@10m} @20m {MA@20m} @50m {MA@50m} @100m {MA@100m} | '
          'error mean {err_mean} m, median {err_median} m | cross-check ok={ok}'.format(
              ok=cross_ok, **flat))
    for p in plots:
        print('  plot: {}'.format(p))
    return 0


def flatten(m):
    flat = {}
    flat.update(m['recall'])
    flat.update(m['sdm'])
    flat.update(m['ma'])
    flat['err_mean'] = m['error_m']['mean']
    flat['err_median'] = m['error_m']['median']
    return flat


if __name__ == '__main__':
    sys.exit(main())
