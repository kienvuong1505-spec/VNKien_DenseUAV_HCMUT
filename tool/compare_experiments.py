# -*- coding: utf-8 -*-
"""Build the B0/B1/B2/B3 comparison table from <results_root>/<run>/metrics.json.

Writes <results_root>/comparison.csv, comparison.md and comparison plots.
Only runs with a metrics.json produced by tool/export_metrics.py (i.e. real
evaluations) are included; smoke-test outputs are ignored.

usage: python tool/compare_experiments.py --results_root <Drive>/DenseUAV_results/results [--baseline B0]
"""
from __future__ import print_function

import argparse
import csv
import json
import os
import sys

import numpy as np

METRIC_COLS = ['R@1', 'R@5', 'R@10', 'AP', 'SDM@1', 'SDM@3', 'SDM@5', 'SDM@10',
               'MA@1m', 'MA@5m', 'MA@10m', 'MA@20m', 'MA@50m', 'MA@100m', 'err_mean_m', 'err_median_m']
CFG_COLS = ['backbone', 'head', 'head_pool', 'lambda_cont', 'sampler_resolved', 'num_epochs', 'batchsize',
            'accum_steps', 'lr', 'seed']
# settings that must be identical in the main comparison (only head / lambda_cont may change)
FAIR_KEYS = ['backbone', 'sampler_resolved', 'num_epochs', 'batchsize', 'accum_steps', 'lr', 'lr_milestones',
             'seed', 'droprate', 'rr', 'ra', 're', 'cj', 'cls_loss', 'feature_loss', 'kl_loss', 'h', 'w',
             'num_bottleneck', 'freeze_backbone_epochs', 'geo_radius', 'geo_L']
ORDER = {'B0': 0, 'B1': 1, 'B2': 2, 'B3': 3}


def load_runs(root):
    runs = []
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name, 'metrics.json')
        if not os.path.isfile(p):
            continue
        m = json.load(open(p))
        if m.get('is_smoke_test'):
            continue
        if 'recall' not in m or 'sdm' not in m or 'ma' not in m:
            continue
        row = dict(run=name, exp=m.get('exp', name))
        row.update(m['recall'])
        row.update(m['sdm'])
        row.update(m['ma'])
        row['err_mean_m'] = m['error_m']['mean']
        row['err_median_m'] = m['error_m']['median']
        cfg = m.get('config', {})
        for k in CFG_COLS:
            row[k] = cfg.get(k)
        row['epochs_done'] = (m.get('train') or {}).get('last_completed_epoch')
        row['_cfg'] = cfg
        row['_dir'] = os.path.join(root, name)
        runs.append(row)
    runs.sort(key=lambda r: (ORDER.get(str(r['exp'])[:2], 9), r['run']))
    return runs


def paired_test(base_dir, run_dir):
    """Exact McNemar test on per-query top-1 outcomes (needs top1_error_m.npy of both runs).

    'top1_exact' = top-1 image at the query location (error < 1 m, equals R@1 on DenseUAV where
    classes have distinct coordinates); 'MA@20m' = top-1 error < 20 m.
    """
    pb, pr = os.path.join(base_dir, 'top1_error_m.npy'), os.path.join(run_dir, 'top1_error_m.npy')
    if not (os.path.isfile(pb) and os.path.isfile(pr)):
        return {}
    eb, er = np.load(pb), np.load(pr)
    if eb.shape != er.shape:
        return {}
    try:
        from scipy.stats import binomtest
    except ImportError:  # pragma: no cover
        return {}
    out = {}
    for name, thr in (('top1_exact', 1.0), ('MA@20m', 20.0)):
        cb, cr = eb < thr, er < thr
        b = int((cb & ~cr).sum())
        c = int((~cb & cr).sum())
        p = float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c > 0 else 1.0
        out[name] = dict(base_only=b, run_only=c, p_value=p)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--results_root', required=True)
    ap.add_argument('--baseline', default='B0', help='run name or exp tag used for the delta columns')
    a = ap.parse_args(argv)
    runs = load_runs(a.results_root)
    if not runs:
        print('[compare] no metrics.json under {}'.format(a.results_root))
        return 1
    base = next((r for r in runs if r['run'] == a.baseline), None) or \
        next((r for r in runs if r['exp'] == a.baseline), None)

    # fairness check
    warnings = []
    for k in FAIR_KEYS:
        vals = {r['run']: r['_cfg'].get(k) for r in runs if k in r['_cfg']}
        if len(set(json.dumps(v, sort_keys=True) for v in vals.values())) > 1:
            warnings.append('{} differs: {}'.format(k, vals))

    cols = ['run', 'exp'] + CFG_COLS + ['epochs_done'] + METRIC_COLS
    delta_cols = ['d_' + c for c in METRIC_COLS] if base else []
    out_csv = os.path.join(a.results_root, 'comparison.csv')
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols + delta_cols)
        for r in runs:
            line = [r.get(c) for c in cols]
            if base:
                line += [None if r.get(c) is None or base.get(c) is None else round(r[c] - base[c], 4)
                         for c in METRIC_COLS]
            w.writerow(line)

    md = ['| run | head | λ_cont | sampler | ' + ' | '.join(METRIC_COLS) + ' |',
          '|' + '---|' * (4 + len(METRIC_COLS))]
    for r in runs:
        md.append('| {} | {} | {} | {} | '.format(r['run'], r['head'], r['lambda_cont'], r['sampler_resolved']) +
                  ' | '.join('' if r.get(c) is None else '{:.2f}'.format(r[c]) for c in METRIC_COLS) + ' |')
    if base:
        md.append('')
        md.append('Δ vs {} (percentage points; errors in metres, lower is better):'.format(base['run']))
        md.append('')
        md.append('| run | ' + ' | '.join(METRIC_COLS) + ' |')
        md.append('|' + '---|' * (1 + len(METRIC_COLS)))
        for r in runs:
            if r is base:
                continue
            md.append('| {} | '.format(r['run']) + ' | '.join(
                '' if r.get(c) is None or base.get(c) is None else '{:+.2f}'.format(r[c] - base[c])
                for c in METRIC_COLS) + ' |')
    if base:
        tests = [(r, paired_test(base['_dir'], r['_dir'])) for r in runs if r is not base]
        tests = [(r, t) for r, t in tests if t]
        if tests:
            md.append('')
            md.append('Paired exact McNemar test vs {} (per-query top-1; b = only {} correct, c = only run correct):'
                      .format(base['run'], base['run']))
            md.append('')
            md.append('| run | top-1 exact: b / c / p | MA@20m: b / c / p |')
            md.append('|---|---|---|')
            for r, t in tests:
                md.append('| {} | {} / {} / {:.3g} | {} / {} / {:.3g} |'.format(
                    r['run'], t['top1_exact']['base_only'], t['top1_exact']['run_only'], t['top1_exact']['p_value'],
                    t['MA@20m']['base_only'], t['MA@20m']['run_only'], t['MA@20m']['p_value']))
            with open(os.path.join(a.results_root, 'paired_tests.json'), 'w') as f:
                json.dump({r['run']: t for r, t in tests}, f, indent=2)
    if warnings:
        md.append('')
        md.append('**Fairness warnings (settings that should be identical in the main comparison):**')
        md += ['- ' + w for w in warnings]
    md.append('')
    md.append('All metrics in %, errors in metres. Same seed/backbone/sampler/budget required for a fair '
              'comparison; short runs are not comparable with the 120-epoch DenseUAV benchmark.')
    with open(os.path.join(a.results_root, 'comparison.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    print('\n'.join(md))
    print('[compare] wrote {} and comparison.md'.format(out_csv))

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        names = [r['run'] for r in runs]
        groups = [('R@1', 'R@5', 'R@10'), ('SDM@1', 'SDM@3', 'SDM@5', 'SDM@10'),
                  ('MA@5m', 'MA@20m', 'MA@50m', 'MA@100m')]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, grp in zip(axes, groups):
            x = np.arange(len(grp))
            wbar = 0.8 / len(runs)
            for i, r in enumerate(runs):
                ax.bar(x + i * wbar, [r.get(c) or 0 for c in grp], wbar, label=r['run'])
            ax.set_xticks(x + wbar * (len(runs) - 1) / 2)
            ax.set_xticklabels(grp)
            ax.set_ylabel('%')
            ax.grid(alpha=.3, axis='y')
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(os.path.join(a.results_root, 'comparison_bars.png'), dpi=120)
        plt.close(fig)

        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        for r in runs:
            sdm_p = os.path.join(r['_dir'], 'SDM@K(1,100).json')
            ma_p = os.path.join(r['_dir'], 'MA@K(1,100)')
            if os.path.isfile(sdm_p):
                s = json.load(open(sdm_p))
                ks = sorted(int(k) for k in s)
                ax[0].plot(ks, [100 * s[str(k)] for k in ks], label=r['run'])
            if os.path.isfile(ma_p):
                m = json.load(open(ma_p))
                ms = sorted(int(k) for k in m)
                ax[1].plot(ms, [100 * m[str(k)] for k in ms], label=r['run'])
            tl = os.path.join(r['_dir'], 'train_log.csv')
            if os.path.isfile(tl):
                rows = list(csv.DictReader(open(tl, newline='')))
                key = 'loss_original' if rows and rows[0].get('loss_original') not in (None, '') else 'loss'
                ax[2].plot([int(x['epoch']) for x in rows], [float(x[key]) for x in rows], label=r['run'])
        ax[0].set_xscale('log')
        ax[0].set_title('SDM@K')
        ax[0].set_xlabel('K')
        ax[1].set_title('MA@K (top-1 error < K m)')
        ax[1].set_xlabel('metres')
        ax[2].set_title('training loss L_original (CE+triplet+KL)')
        ax[2].set_xlabel('epoch')
        for x in ax:
            x.grid(alpha=.3)
            x.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(a.results_root, 'comparison_curves.png'), dpi=120)
        plt.close(fig)
        print('[compare] plots: comparison_bars.png, comparison_curves.png')
    except Exception as e:  # pragma: no cover
        print('[compare] plotting skipped: {}'.format(e))
    return 0


if __name__ == '__main__':
    sys.exit(main())
