# -*- coding: utf-8 -*-
"""Consistent Multi-Anchor Voting ("nhiều góc cùng đồng ý") on SegFormer (LoveDA) masks.

anchors  every anchor strategy (1 point, best single pair, consistent voting with M = 3 / 5) on M4
models   the reported strategy (consistent_multi, M = 5, conf_mean) against the 1-point and the
         best-pair ones, on every ViT whose features are given (M0 ViT-S+FSRA, M4 ViT-B+RDR+Cont)

alpha (and the gate threshold tau) are selected by campus cross-validation: chosen on two test
campuses, scored on the other two, averaged over the three possible 2 + 2 cuts (tool/spatial_cv.py),
with an exact McNemar test per cut.  The parts are independent and can be run one after the other:

    python scripts/evaluate_consistent_multi_across_vits.py --data_root <DenseUAV> --part anchors
    python scripts/evaluate_consistent_multi_across_vits.py --data_root <DenseUAV> --part models \
        --m0_features <M0.mat>
"""
from __future__ import division, print_function

import argparse
import json
import os
import sys
import time

import numpy as np

# Windows consoles default to a legacy code page that cannot print Vietnamese
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tool.config import load_config  # noqa: E402
from tool.retrieval_metrics import load_vit_features, parse_gps_file, positions_for_labels, mcnemar  # noqa: E402
from models.geometry.pipeline import GeometryFeatures, geometry_config  # noqa: E402
from models.geometry.geometric_matching import GeometryMatcher  # noqa: E402
from models.geometry.quality import DEFAULTS as QUALITY_DEFAULTS  # noqa: E402
from models.hybrid.hybrid_similarity import vit_similarity, topk_indices  # noqa: E402
from scripts.evaluate_hybrid import (  # noqa: E402
    align_dataset, hybrid_config, evaluate_vit_only, evaluate_hybrid_config,
    compute_topk_geometry, campus_cross_validation,
)

CV_ALPHAS = (0.70, 0.75, 0.80, 0.83, 0.85, 0.88, 0.90, 0.92, 0.95, 0.97, 1.00)
CV_TAUS = (0.05, 0.08, 0.12, float('inf'))

ONE_POINT = ('1 điểm: nearest_vertex', 3, dict(anchor_mode='nearest_vertex'))
BEST_PAIR = ('Cặp tốt nhất: multi_anchor (M=3)', 3, dict(anchor_mode='multi_anchor'))
REPORTED = ('Đồng thuận: consistent_multi (M=5, conf_mean)', 5,
            dict(anchor_mode='consistent_multi', multi_agg='conf_mean'))
ANCHOR_SPECS = [
    ('Tâm ảnh: image_center', 3, dict(anchor_mode='image_center')), ONE_POINT, BEST_PAIR,
    ('Cặp tốt nhất: multi_anchor (M=5)', 5, dict(anchor_mode='multi_anchor')),
] + [('Đồng thuận: consistent_multi (M={}, {})'.format(m, agg), m, dict(anchor_mode='consistent_multi', multi_agg=agg))
     for m in (3, 5) for agg in ('mean', 'conf_mean', 'sym_mean', 'top2_mean')]


def build_matcher(q_feats, g_feats, g_cfg):
    return GeometryMatcher(
        q_feats, g_feats,
        num_rings=g_cfg['num_rings'],
        num_sectors=g_cfg['num_sectors'],
        weight_function=g_cfg['weight_function'],
        normalization=g_cfg['normalization'],
        anchor_mode=g_cfg['anchor_mode'],
        rotation_mode=g_cfg['rotation_mode'],
        rotation_search=g_cfg['rotation_search'],
        rotation_upsample=g_cfg.get('rotation_upsample', 8),
        min_valid_cell=g_cfg.get('min_valid_cell', 0.5),
        position_sigma=g_cfg.get('position_sigma', 0.35),
        scale_search=g_cfg.get('scale_search', True),
        multi_agg=g_cfg.get('multi_agg', 'conf_mean'),
    )


class Bench(object):
    """One ViT feature file with the M = 3 and M = 5 geometry caches."""

    def __init__(self, path, gps, geometry, g_base, h_base, q_cfg):
        raw = load_vit_features(path)
        self.geo = {}
        for m, (q, g) in geometry.items():
            self.vit, qf, gf = align_dataset(dict(raw), q, g)
            self.geo[m] = (qf, gf)
        self.g_base, self.h_base, self.q_cfg = g_base, h_base, q_cfg
        self.ql, self.gl = self.vit['query_label'], self.vit['gallery_label']
        self.q_ll, self.g_ll = positions_for_labels(self.ql, gps), positions_for_labels(self.gl, gps)
        self.sim = vit_similarity(self.vit['query_f'], self.vit['gallery_f'])
        self.topk = topk_indices(self.sim, int(h_base['top_k']))
        qf, gf = self.geo[max(self.geo)]
        self.base, _, rank = evaluate_vit_only(self.sim, self.topk, self.ql, self.gl, self.q_ll, self.g_ll, qf, gf, q_cfg)
        self.hit0 = self.gl[rank[:, 0]] == self.ql

    def variant(self, spec, gate):
        label, m, override = spec
        qf, gf = self.geo[m]
        g_cfg = dict(self.g_base, **override)
        matcher = build_matcher(qf, gf, g_cfg)
        s_l, _ = compute_topk_geometry(matcher, self.topk)
        pre = dict(matcher=matcher, topk_idx=self.topk, s_l_topk=s_l)
        out = {}
        for tag, alpha in (('leb_top20', 0.0), ('alpha_0.85', 0.85)):
            h = dict(self.h_base, alpha=alpha, adaptive_alpha=alpha > 0, margin_gate=False)
            met, _, rank = evaluate_hybrid_config(self.sim, self.ql, self.gl, self.q_ll, self.g_ll, qf, gf, g_cfg, h,
                                                  self.q_cfg, precomputed=pre)
            out[tag] = dict(metrics=met, mcnemar=mcnemar(self.hit0, self.gl[rank[:, 0]] == self.ql))
        for tag, taus in (('campus_cv', None),) + ((('campus_cv_gate', CV_TAUS),) if gate else ()):
            h = dict(self.h_base, adaptive_alpha=True, margin_gate=taus is not None)
            out[tag], _ = campus_cross_validation(self.sim, self.topk, s_l, self.ql, self.gl, self.q_ll, self.g_ll, qf, gf,
                                                  g_cfg, h, self.q_cfg, alphas=CV_ALPHAS, taus=taus, reference=gate)
        cv = out['campus_cv']
        print('  {:48s} Leb {:5.2f} | a=0.85 {:5.2f} | campus CV {:5.2f} ({:+.2f}, p {:.3f}-{:.3f})'.format(
            label, 100 * out['leb_top20']['metrics']['recall@1'], 100 * out['alpha_0.85']['metrics']['recall@1'],
            100 * cv['mean']['recall@1'], cv['delta_recall1_pct'], *cv['p_range']), flush=True)
        return out


def cuts_text(cv):
    return ', '.join('+{}/-{}'.format(c['gained'], c['lost']) for c in cv['pairings'].values())


def write_markdown(data, path):
    lines = ['Siêu tham số chọn bằng kiểm định chéo theo cụm trường (2 trường chọn, 2 trường chấm; trung bình 3 cách chia).', '']
    part = data.get('anchors')
    if part:
        base = 100 * part['vit_only']['recall@1']
        lines += ['# 1. Chiến lược điểm neo trên M4 (R@1 gốc = {:.2f}%)'.format(base), '',
                  '| Chiến lược điểm neo | Thuần Lebesgue Top-20 R@1 / SDM@1 / sai số | Hybrid α=0.85 [được/mất, p] | Hybrid CV theo trường [được/mất từng cách chia; p] |',
                  '|---|---:|---:|---:|']
        for name, r in part['variants'].items():
            l, f, cv = r['leb_top20']['metrics'], r['alpha_0.85'], r['campus_cv']
            lines.append('| {} | {:.2f} / {:.2f} / {:.1f} m | {:.2f} ({:+.2f}) [{}/{}, p={:.3f}] | {:.2f} ({:+.2f}) [{}; p {:.3f}–{:.3f}] |'.format(
                name, 100 * l['recall@1'], 100 * l['sdm@1'], l['mean_error_m'], 100 * f['metrics']['recall@1'],
                100 * f['metrics']['recall@1'] - base, f['mcnemar']['b_only'], f['mcnemar']['a_only'], f['mcnemar']['p_value'],
                100 * cv['mean']['recall@1'], cv['delta_recall1_pct'], cuts_text(cv), *cv['p_range']))
        lines.append('')
    if data.get('models'):
        lines += ['# 2. Ghép Lebesgue vào từng mô hình ViT', '',
                  '| ViT | Cấu hình | R@1 (%) | ΔR@1 | R@5 (%) | SDM@1 (%) | MA@20m (%) | Sai số TB (m) | Kiểm định |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---|']
        for vit, part in data['models'].items():
            b = part['vit_only']

            def row(title, m, test):
                lines.append('| {} | {} | {:.2f} | {:+.2f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {} |'.format(
                    vit, title, 100 * m['recall@1'], 100 * (m['recall@1'] - b['recall@1']), 100 * m['recall@5'],
                    100 * m['sdm@1'], 100 * m['ma@20m'], m['mean_error_m'], test))
            row('Chỉ ViT', b, '—')
            for name, r in part['variants'].items():
                row('Thuần Lebesgue Top-20, ' + name, r['leb_top20']['metrics'], '—')
                f = r['alpha_0.85']
                row(name + ', α=0.85', f['metrics'], '{}/{}, p={:.3f}'.format(
                    f['mcnemar']['b_only'], f['mcnemar']['a_only'], f['mcnemar']['p_value']))
                for tag, title in (('campus_cv', 'CV theo trường'), ('campus_cv_gate', 'CV theo trường + cổng')):
                    cv = r[tag]
                    row('{}, {}'.format(name, title), cv['mean'], '{}; p {:.3f}–{:.3f}'.format(cuts_text(cv), *cv['p_range']))
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_root', default=os.environ.get('DENSEUAV_DATA_ROOT', ''),
                    help='Path to DenseUAV dataset root (or set DENSEUAV_DATA_ROOT)')
    ap.add_argument('--part', default='all', choices=['anchors', 'models', 'all'])
    ap.add_argument('--m0_features', default='', help='Optional path to M0 (ViT-S/16 + FSRA) pytorch_result_1.mat')
    ap.add_argument('--m4_features', default=os.path.join(ROOT, 'results', 'M4', 'pytorch_result_1.mat'),
                    help='Path to M4 (DenseUAV_unified) pytorch_result_1.mat')
    ap.add_argument('--out_dir', default=os.path.join(ROOT, 'results', 'consistent_multi_vit_comparison'))
    args = ap.parse_args(argv)
    if not args.data_root:
        ap.error('Please pass --data_root or set DENSEUAV_DATA_ROOT.')

    t0 = time.time()
    cfg = load_config(os.path.join(ROOT, 'configs', 'vit_lebesgue_segformer.yaml'))
    g_base = geometry_config(cfg.get('geometry'), rotation_mode='circular_shift', scale_search=True)
    h_base = hybrid_config(cfg.get('hybrid'))
    q_cfg = dict(QUALITY_DEFAULTS)
    q_cfg.update(cfg.get('quality') or {})
    gps = parse_gps_file(os.path.join(args.data_root, 'Dense_GPS_ALL.txt'))
    geometry = {m: tuple(GeometryFeatures.load(os.path.join(ROOT, 'cache', 'geometry', tag, view + '.npz'))
                         for view in ('query_drone', 'gallery_satellite'))
                for m, tag in ((3, 'segformer_loveda'), (5, 'segformer_loveda_a5'))}

    new = {}
    if args.part in ('anchors', 'all'):
        b = Bench(args.m4_features, gps, geometry, g_base, h_base, q_cfg)
        new['anchors'] = dict(vit_only=b.base, variants={s[0]: b.variant(s, gate=False) for s in ANCHOR_SPECS})
    if args.part in ('models', 'all'):
        new['models'] = {}
        for name, path in (('M0 (ViT-S/16 + FSRA)', args.m0_features), ('M4 (ViT-B/16 + RDR + Cont)', args.m4_features)):
            if path:
                print(name, flush=True)
                b = Bench(path, gps, geometry, g_base, h_base, q_cfg)
                new['models'][name] = dict(vit_only=b.base, variants={
                    s[0]: b.variant(s, gate=True) for s in (ONE_POINT, BEST_PAIR, REPORTED)})

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, 'summary.json')
    data = {}
    if os.path.isfile(json_path):
        with open(json_path, encoding='utf-8') as f:
            data = {k: v for k, v in json.load(f).items() if k in ('anchors', 'models')}
    data.update(new)
    payload = json.dumps(data, indent=2, ensure_ascii=False)
    with open(json_path, 'w', encoding='utf-8') as f:
        f.write(payload)
    write_markdown(data, os.path.join(args.out_dir, 'report.md'))
    print('Done in {:.1f}s. Saved {}'.format(time.time() - t0, json_path))


if __name__ == '__main__':
    main()
