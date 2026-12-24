# -*- coding: utf-8 -*-
"""Compute every hybrid-system number of the LaTeX report (no training, no network).

Hyper-parameters are always selected by campus cross-validation (tool/spatial_cv.py): chosen on two
test campuses, scored on the other two, averaged over the three possible 2 + 2 cuts.

Run from the DenseUAV_unified root.  Sections are independent, so they can run in parallel:

    python report/scripts/compute_report_metrics.py --data_root <DenseUAV> --m0_features <M0.mat> \
        --sections costs,ablation --out part1.json
    python report/scripts/compute_report_metrics.py --merge part1.json part2.json \
        --out results/report_metrics_final.json

Latency is NOT measured here: see report/scripts/measure_online_latency.py.
"""
from __future__ import division, print_function

import argparse
import json
import math
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch

# Windows consoles default to a legacy code page that cannot print Vietnamese
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tool.config import load_config
from tool.retrieval_metrics import (
    load_vit_features, parse_gps_file, positions_for_labels,
    evaluate_ranking, scalar_metrics, mcnemar, average_precision_legacy,
)
from tool.spatial_cv import campus_clusters, campus_pair_folds, leakage_rate, location_folds
from models.taskflow import make_model
from models.geometry.pipeline import GeometryFeatures, geometry_config
from models.geometry.geometric_matching import GeometryMatcher
from models.geometry.quality import DEFAULTS as QUALITY_DEFAULTS
from models.hybrid.hybrid_similarity import vit_similarity, topk_indices
from scripts.evaluate_hybrid import (
    align_dataset, hybrid_config, evaluate_vit_only, evaluate_hybrid_config,
    compute_topk_geometry, campus_cross_validation,
)

SECTIONS = ('costs', 'baselines', 'ablation', 'altitude', 'yaw', 'noise', 'sparse')
CV_ALPHAS = (0.70, 0.75, 0.80, 0.83, 0.85, 0.88, 0.90, 0.92, 0.95, 0.97, 1.00)
CV_TAUS = (0.05, 0.08, 0.12, float('inf'))


def dir_size_mb(path):
    if os.path.isfile(path):
        return round(os.path.getsize(path) / (1024.0 * 1024.0), 2)
    if os.path.isdir(path):
        total = 0
        for r, _, fs in os.walk(path):
            for f in fs:
                total += os.path.getsize(os.path.join(r, f))
        return round(total / (1024.0 * 1024.0), 2)
    return None


def count_vit_params(backbone, head, block=2, nclasses=2256):
    opt = argparse.Namespace(
        backbone=backbone, head=head, head_pool='max',
        h=224, w=224, block=block, droprate=0.5,
        num_bottleneck=512, nclasses=nclasses,
        backbone_pretrained=0, backbone_weights='', load_from='',
    )
    m = make_model(opt)
    total = sum(p.numel() for p in m.parameters())
    bb = sum(p.numel() for p in m.backbone.parameters())
    hd = sum(p.numel() for p in m.head.parameters())
    return dict(total=int(total), backbone=int(bb), head=int(hd)), m


def count_segformer_params():
    info = dict(source='unavailable', total=None, encoder=None, decode_head=None)
    try:
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        # Try cached HF config first
        try:
            cfg = SegformerConfig.from_pretrained(
                'wu-pr-gw/segformer-b2-finetuned-with-LoveDA', local_files_only=True
            )
            src = 'hf_local_cache'
        except Exception:
            # Exact official MiT-B2 + LoveDA 8-class architecture config
            cfg = SegformerConfig(
                num_channels=3,
                num_encoder_blocks=4,
                depths=[3, 4, 6, 3],
                sr_ratios=[8, 4, 2, 1],
                hidden_sizes=[64, 128, 320, 512],
                patch_sizes=[7, 3, 3, 3],
                strides=[4, 2, 2, 2],
                num_attention_heads=[1, 2, 5, 8],
                mlp_ratios=[4, 4, 4, 4],
                decoder_hidden_size=768,
                num_labels=8,
            )
            src = 'segformer_b2_config_spec'
        m = SegformerForSemanticSegmentation(cfg)
        total = sum(p.numel() for p in m.parameters())
        enc = sum(p.numel() for p in m.segformer.parameters())
        dec = sum(p.numel() for p in m.decode_head.parameters())
        info = dict(source=src, total=int(total), encoder=int(enc), decode_head=int(dec))
    except Exception as e:
        info['error'] = str(e)
    return info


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


def parse_height(key):
    base = os.path.basename(key).upper()
    if 'H80' in base:
        return 'H80'
    if 'H90' in base:
        return 'H90'
    if 'H100' in base:
        return 'H100'
    return 'OTHER'


def clone_feats_with_modified(feats, **overrides):
    kw = {k: getattr(feats, k) for k in GeometryFeatures.FIELDS if getattr(feats, k) is not None}
    kw.update(overrides)
    return GeometryFeatures(meta=dict(feats.meta), **kw)


def rotate_feats_yaw(q_feats, deg):
    """Rotate fine-grid histogram [n, A, S, 3, Fr, Ft] and anchor_offset [n, A, 2] CCW by deg degrees.
    Matches models/geometry/rotation_alignment.py convention (positive CCW angle shifts sector axis forward).
    """
    hist = np.asarray(q_feats.hist, dtype=np.float64)
    va = np.asarray(q_feats.valid_area, dtype=np.float64)
    off = np.asarray(q_feats.anchor_offset, dtype=np.float64).copy()
    Ft = hist.shape[-1]
    shift_f = (deg / 360.0) * Ft  # fractional shift in fine-sector bins
    rad = math.radians(deg)
    ca, sa = math.cos(rad), math.sin(rad)
    # Rotate anchor offsets CCW in y-up coordinates
    ox, oy = off[..., 0].copy(), off[..., 1].copy()
    off[..., 0] = ca * ox - sa * oy
    off[..., 1] = sa * ox + ca * oy

    if abs(shift_f - round(shift_f)) < 1e-6:
        sh = int(round(shift_f)) % Ft
        hist_r = np.roll(hist, sh, axis=-1)
        va_r = np.roll(va, sh, axis=-1)
    else:
        # Linear circular interpolation along fine-sector axis
        idx = (np.arange(Ft, dtype=np.float64) - shift_f) % Ft
        i0 = np.floor(idx).astype(np.int64) % Ft
        i1 = (i0 + 1) % Ft
        w1 = (idx - np.floor(idx)).reshape((1,) * (hist.ndim - 1) + (Ft,))
        w0 = 1.0 - w1
        hist_r = w0 * hist[..., i0] + w1 * hist[..., i1]
        w1v = (idx - np.floor(idx)).reshape((1,) * (va.ndim - 1) + (Ft,))
        va_r = (1.0 - w1v) * va[..., i0] + w1v * va[..., i1]
    return clone_feats_with_modified(
        q_feats,
        hist=hist_r.astype(np.float32),
        valid_area=va_r.astype(np.float32),
        anchor_offset=off.astype(np.float32),
    )


def degrade_feats(q_feats, noise_std=0.0, drop_prob=0.0, rel_scale=1.0, empty=False, seed=666):
    if empty:
        return clone_feats_with_modified(
            q_feats,
            hist=np.zeros_like(q_feats.hist),
            anchor_used=np.zeros_like(q_feats.anchor_used),
            anchor_conf=np.zeros_like(q_feats.anchor_conf),
            fallback=np.ones_like(q_feats.fallback),
            reliability=np.zeros_like(q_feats.reliability),
            building_ratio=np.zeros_like(q_feats.building_ratio),
            n_polygons=np.zeros_like(q_feats.n_polygons),
        )
    rng = np.random.default_rng(seed)
    hist = np.asarray(q_feats.hist, dtype=np.float32).copy()
    if noise_std > 0:
        scale = np.maximum(np.mean(hist, axis=(-2, -1), keepdims=True), 1e-4)
        hist = np.clip(hist + rng.normal(0.0, noise_std, size=hist.shape).astype(np.float32) * scale, 0.0, None)
    if drop_prob > 0:
        keep = (rng.random(size=hist.shape) >= drop_prob).astype(np.float32)
        hist = hist * keep
    rel = np.clip(np.asarray(q_feats.reliability, dtype=np.float32) * rel_scale, 0.0, 1.0)
    return clone_feats_with_modified(q_feats, hist=hist, reliability=rel)


def compact(m, extra=None):
    keep = (
        'n_query', 'recall@1', 'recall@5', 'recall@10', 'sdm@1', 'sdm@3', 'sdm@5', 'sdm@10',
        'ma@5m', 'ma@10m', 'ma@20m', 'ma@50m', 'ma@100m',
        'mean_error_m', 'median_error_m', 'ms_per_query', 'inference_time_s',
        'alpha', 'alpha_fold_a', 'alpha_fold_b', 'margin_tau', 'gated_query_rate',
        'query_anchor_fallback_rate', 'gallery_anchor_fallback_rate',
        'query_geometry_off_rate', 'pair_geometry_off_rate', 'mean_pair_confidence',
    )
    out = {k: m[k] for k in keep if k in m}
    if extra:
        out.update(extra)
    return out


def eval_subset_metrics(rank, q_labels, g_labels, q_ll, g_ll, mask):
    res = evaluate_ranking(
        rank[mask], q_labels[mask], g_labels, q_ll[mask], g_ll,
        recall_ks=(1, 5, 10), sdm_ks=(1, 3, 5, 10), ma_thresholds=(5, 10, 20, 50, 100)
    )
    return scalar_metrics(res)


def cv_row(summary):
    """Compact campus-CV record kept in the JSON (mean of the three cuts + every cut)."""
    return OrderedDict(
        [('mean', summary['mean']), ('delta_recall1_pct', round(summary['delta_recall1_pct'], 3)),
         ('p_range', summary['p_range']), ('pairings', summary['pairings'])]
        + [(k, summary[k]) for k in ('leave_one_campus_out', 'random_location_split') if k in summary])


class Bench(object):
    """One ViT + the 5-corner LoveDA geometry, with the reported configuration."""

    def __init__(self, mat_path, gps, q_raw, g_raw, g_cfg, h_cfg, q_cfg):
        vit = load_vit_features(mat_path)
        self.vit, self.qf, self.gf = align_dataset(vit, q_raw, g_raw, allow_subset=False)
        self.ql, self.gl = self.vit['query_label'], self.vit['gallery_label']
        self.q_ll, self.g_ll = positions_for_labels(self.ql, gps), positions_for_labels(self.gl, gps)
        self.sim = vit_similarity(self.vit['query_f'], self.vit['gallery_f'])
        self.g_cfg, self.h_cfg, self.q_cfg = g_cfg, h_cfg, q_cfg
        self.topk = topk_indices(self.sim, h_cfg['top_k'])
        self.m0, _, self.rank0 = evaluate_vit_only(self.sim, self.topk, self.ql, self.gl, self.q_ll, self.g_ll,
                                                   self.qf, self.gf, q_cfg)
        self.hit0 = (self.gl[self.rank0[:, 0]] == self.ql)

    def scores(self, qf=None, **g_override):
        g_cfg = dict(self.g_cfg, **g_override)
        qf = self.qf if qf is None else qf
        matcher = build_matcher(qf, self.gf, g_cfg)
        s_l, _ = compute_topk_geometry(matcher, self.topk)
        return dict(matcher=matcher, topk_idx=self.topk, s_l_topk=s_l), g_cfg, qf

    def fixed(self, pre, alpha, tau=None):
        """Re-ranking with a FIXED alpha (0 = Lebesgue only) and an optional fixed gate."""
        geo, g_cfg, qf = pre
        h = dict(self.h_cfg, alpha=alpha, adaptive_alpha=(0.0 < alpha < 1.0), margin_gate=tau is not None)
        if tau is not None:
            h.update(margin_tau=tau, margin_rank_gap=6)
        m, _, rank = evaluate_hybrid_config(self.sim, self.ql, self.gl, self.q_ll, self.g_ll, qf, self.gf,
                                            g_cfg, h, self.q_cfg, precomputed=geo)
        return m, rank

    def campus_cv(self, pre, gate=False, reference=True):
        geo, g_cfg, qf = pre
        return campus_cross_validation(
            self.sim, self.topk, geo['s_l_topk'], self.ql, self.gl, self.q_ll, self.g_ll, qf, self.gf, g_cfg,
            dict(self.h_cfg, adaptive_alpha=True, margin_gate=gate), self.q_cfg, alphas=CV_ALPHAS,
            taus=CV_TAUS if gate else None, reference=reference)

    def mcnemar(self, rank):
        return mcnemar(self.hit0, self.gl[rank[:, 0]] == self.ql)

    def subset(self, rank, mask):
        return eval_subset_metrics(rank, self.ql, self.gl, self.q_ll, self.g_ll, mask)


def section_costs(ctx):
    params = OrderedDict()
    for label, bb, hd, blk in [
        ('M0 (ViTS-224 + FSRA)', 'ViTS-224', 'FSRA', 2),
        ('M1 (ViTB-224 + SingleBranch)', 'ViTB-224', 'SingleBranch', 1),
        ('M2 (ViTB-224 + FSRA)', 'ViTB-224', 'FSRA', 2),
        ('M3/M4 (ViTB-224 + RDR-Head)', 'ViTB-224', 'RadialDecayRingHead', 2),
    ]:
        params[label], _ = count_vit_params(bb, hd, block=blk, nclasses=2256)
    params['SegFormer-B2 (LoveDA 8-class)'] = count_segformer_params()
    disk = OrderedDict([
        ('M4_best_pth_mb', dir_size_mb(os.path.join(ROOT, 'results', 'M4', 'best.pth'))),
        ('M4_features_mat_mb', dir_size_mb(ctx.args.m4_features)),
        ('mask_cache_segformer_loveda_mb', dir_size_mb(os.path.join(ROOT, 'cache', 'masks', 'segformer_loveda'))),
        ('geo_cache_a3_mb', dir_size_mb(os.path.join(ROOT, 'cache', 'geometry', 'segformer_loveda'))),
        ('geo_cache_a5_mb', dir_size_mb(ctx.args.geom_cache)),
    ])
    with open(os.path.join(ctx.args.geom_cache, 'summary.json'), encoding='utf-8') as f:
        geo = json.load(f)
    offline = OrderedDict()
    for view, tag in (('query_drone', 'query_uav'), ('gallery_satellite', 'gallery_sat')):
        v = geo['views'][view]
        offline[tag] = OrderedDict(
            [('n', v['n_images']), ('seconds', v['seconds']), ('ms_per_img', round(1000.0 * v['seconds'] / v['n_images'], 2))]
            + [(k, v[k]) for k in ('anchor_fallback_rate', 'valid_mask_rate', 'mean_reliability', 'mean_building_ratio',
                                   'mean_seg_conf', 'mean_entropy', 'mean_n_polygons', 'mean_n_vertices')])
    return OrderedDict(compute_costs=OrderedDict(params=params, disk_sizes_mb=disk, offline_geometry_extraction=offline))


def section_baselines(ctx):
    rows = OrderedDict()
    for name in ctx.models:
        b = ctx.bench(name)
        rows[name] = compact(b.m0, {'mAP': float(average_precision_legacy(b.sim, b.ql, b.gl)),
                                    'topk_coverage': b.m0['topk_coverage']})
    b = ctx.bench('M4')
    groups = campus_clusters(b.q_ll)
    protocol = OrderedDict(
        campus_query_counts=np.bincount(groups).tolist(),
        campus_location_counts=[int(len(np.unique(b.ql[groups == i]))) for i in range(groups.max() + 1)],
        neighbour_in_other_fold_pct=OrderedDict(
            [('random_location_split', round(100.0 * leakage_rate(b.q_ll, location_folds(b.ql)), 1))]
            + [(k, round(100.0 * leakage_rate(b.q_ll, f), 1)) for k, f in campus_pair_folds(groups).items()]))
    return OrderedDict(visual_baselines=rows, cv_protocol=protocol)


def section_ablation(ctx):
    b = ctx.bench('M4')
    base = b.scores()
    scan = OrderedDict()
    for a in (0.0, 0.25, 0.50, 0.75, 0.85, 0.90, 0.95, 1.0):
        m, rank = b.fixed(base, a)
        scan['%.2f' % a] = compact(m, {'mcnemar': b.mcnemar(rank)})

    def variant(tag, pre=None, **ov):
        if ov.get('rotation_mode') == 'interpolated':
            ov['rotation_upsample'] = 4                   # 11.25 degree steps for 8 sectors
        pre = pre or b.scores(**ov)
        m_leb, _ = b.fixed(pre, 0.0)
        m_85, r85 = b.fixed(pre, 0.85)
        cv, _ = b.campus_cv(pre, reference=False)
        print('  [{}] Leb={:.2f} | a0.85={:.2f} | campus CV={:.2f} (p {:.3f}-{:.3f}) err={:.2f}'.format(
            tag, 100 * m_leb['recall@1'], 100 * m_85['recall@1'], 100 * cv['mean']['recall@1'],
            cv['p_range'][0], cv['p_range'][1], cv['mean']['mean_error_m']), flush=True)
        return OrderedDict([('leb_top20', compact(m_leb)), ('alpha_0.85', compact(m_85, {'mcnemar': b.mcnemar(r85)})),
                            ('campus_cv', cv_row(cv))])

    default = variant('default', pre=base)
    out = OrderedDict(alpha_scan=scan)
    out['rotation'] = OrderedDict([
        ('none', variant('rot:none', rotation_mode='none', rotation_search=False)),
        ('circular_shift', default),
        ('interpolated', variant('rot:interp', rotation_mode='interpolated')),
    ])
    out['weight'] = OrderedDict([
        ('uniform', variant('w:uniform', weight_function='uniform')), ('linear', default),
        ('exponential', variant('w:exp', weight_function='exponential')),
    ])
    out['partition'] = OrderedDict([
        ('3x8', default), ('3x16', variant('grid:3x16', num_sectors=16)),
        ('4x16', variant('grid:4x16', num_rings=4, num_sectors=16)),
    ])
    out['normalization'] = OrderedDict([
        ('raw', default), ('cell_average', variant('norm:cell_avg', normalization='cell_average')),
        ('l2', variant('norm:l2', normalization='l2')),
    ])
    out['scale_search'] = OrderedDict([
        ('single_1.0', variant('scale:single', scale_search=False)), ('multi_0.8_1.0_1.2', default),
    ])
    return OrderedDict(m4_cm5_ablations=out)


def section_altitude(ctx):
    """Tables by altitude, winning scale, and gained / lost queries, for every model."""
    alt, changed, scale = OrderedDict(), OrderedDict(), OrderedDict()
    for name in ctx.models:
        b = ctx.bench(name)
        pre = b.scores()
        heights = np.array([parse_height(k) for k in b.vit['query_key']])
        entry, change = OrderedDict(), OrderedDict()
        for tag, gate in (('campus_cv', False), ('campus_cv_gate', True)):
            cv, ranks = b.campus_cv(pre, gate=gate)
            cuts = list(cv['pairings'])
            per_h = OrderedDict()
            for h in ('H80', 'H90', 'H100'):
                rows = [b.subset(ranks[c], heights == h) for c in cuts]
                per_h[h] = OrderedDict((k, float(np.mean([r[k] for r in rows]))) for k in rows[0])
            entry[tag] = OrderedDict(overall=cv_row(cv), per_height=per_h)
            hits = [b.gl[ranks[c][:, 0]] == b.ql for c in cuts]
            always = lambda sel: [b.vit['query_key'][i].replace('query_drone/', '').rsplit('.', 1)[0]
                                  for i in np.flatnonzero(np.all(sel, axis=0))]
            change[tag] = OrderedDict(
                per_cut=OrderedDict((c, OrderedDict((k, cv['pairings'][c][k]) for k in ('gained', 'lost', 'p_value')))
                                    for c in cuts),
                gained_in_all_cuts=always([~b.hit0 & h for h in hits]),
                lost_in_all_cuts=always([b.hit0 & ~h for h in hits]))
            print('  {} {}: R@1={:.2f} d={:+.2f}'.format(name, tag, 100 * cv['mean']['recall@1'], cv['delta_recall1_pct']),
                  flush=True)
        m85, r85 = b.fixed(pre, 0.85)
        entry['alpha_0.85'] = compact(m85, {'mcnemar': b.mcnemar(r85)})
        entry['visual_per_height'] = OrderedDict((h, b.subset(b.rank0, heights == h)) for h in ('H80', 'H90', 'H100'))
        alt[name], changed[name] = entry, change
        if name == 'M4':
            mt = pre[0]['matcher']
            best = np.stack([np.asarray(mt.similarity(i, b.topk[i])[2]['scale']) for i in range(len(b.ql))])
            for h in ('H80', 'H90', 'H100'):
                scale[h] = OrderedDict(('s=%.1f' % v, round(100.0 * float(np.mean(np.abs(best[heights == h] - v) < 1e-4)), 2))
                                       for v in mt.g_scales)
    return OrderedDict(altitude_breakdown=alt, scale_distribution_m4=scale, gained_lost_campus_cv=changed)


def section_yaw(ctx):
    b = ctx.bench('M4')
    out = OrderedDict()
    for deg in (0.0, 90.0, 180.0, 270.0, 22.5):
        qr, row = rotate_feats_yaw(b.qf, deg), OrderedDict()
        for mode in ('none', 'circular_shift', 'interpolated'):
            pre = b.scores(qf=qr, rotation_mode=mode, rotation_search=(mode != 'none'), rotation_upsample=4)
            m_leb, _ = b.fixed(pre, 0.0)
            m_hyb, _ = b.fixed(pre, 0.85)
            row[mode] = dict(hyb_r1=round(100.0 * m_hyb['recall@1'], 2), hyb_sdm1=round(100.0 * m_hyb['sdm@1'], 2),
                             leb_top20_r1=round(100.0 * m_leb['recall@1'], 2))
        out['%.1f' % deg] = row
        print('  yaw {:5.1f}: {}'.format(deg, json.dumps(row)), flush=True)
    return OrderedDict(yaw_rotation_m4_cm5=out)


def section_noise(ctx):
    """Gate vs no gate at the SAME alpha = 0.85 while the query descriptors degrade."""
    b = ctx.bench('M4')
    out = OrderedDict()
    for name, kw in [
        ('level_0_clean', dict()),
        ('level_1_mild', dict(noise_std=0.15, drop_prob=0.10, rel_scale=0.80)),
        ('level_2_medium', dict(noise_std=0.35, drop_prob=0.25, rel_scale=0.55)),
        ('level_3_heavy', dict(noise_std=0.60, drop_prob=0.45, rel_scale=0.30)),
        ('degenerate_empty', dict(empty=True)),
    ]:
        pre = b.scores(qf=degrade_feats(b.qf, **kw))
        m_leb, _ = b.fixed(pre, 0.0)
        m_ng, r_ng = b.fixed(pre, 0.85)
        m_g, r_g = b.fixed(pre, 0.85, tau=0.08)
        mc = mcnemar(b.gl[r_ng[:, 0]] == b.ql, b.gl[r_g[:, 0]] == b.ql)
        out[name] = OrderedDict(
            mean_rel_q=round(float(np.mean(pre[2].reliability)), 3),
            mean_pair_confidence=round(m_ng['mean_pair_confidence'], 3),
            pair_off_rate_pct=round(100.0 * m_ng['pair_geometry_off_rate'], 1),
            leb_top20_r1=round(100.0 * m_leb['recall@1'], 2),
            no_gate_a85_r1=round(100.0 * m_ng['recall@1'], 2), gate_a85_r1=round(100.0 * m_g['recall@1'], 2),
            delta_gate_vs_visual=round(100.0 * (m_g['recall@1'] - b.m0['recall@1']), 2),
            mcnemar_gate_vs_nogate=mc)
        print('  {}: {}'.format(name, json.dumps(out[name])), flush=True)
    return OrderedDict(mask_noise_m4_cm5=out)


def section_sparse(ctx):
    """Random removal of gallery LOCATIONS; visual vs hybrid with the fixed gate (alpha 0.85, tau 0.08)."""
    b = ctx.bench('M4')
    classes, out = np.unique(b.gl), OrderedDict()
    for frac in (1.0, 0.5, 0.25):
        keep_cls = classes if frac >= 1.0 else np.random.default_rng(666).choice(
            classes, size=max(1, int(round(len(classes) * frac))), replace=False)
        keep = np.flatnonzero(np.isin(b.gl, keep_cls))
        sv, gl, gll, gf = b.sim[:, keep], b.gl[keep], b.g_ll[keep], b.gf.take(keep)
        tk = topk_indices(sv, b.h_cfg['top_k'])
        mv, rv, _ = evaluate_vit_only(sv, tk, b.ql, gl, b.q_ll, gll, b.qf, gf, b.q_cfg)
        mt = build_matcher(b.qf, gf, b.g_cfg)
        sl, _ = compute_topk_geometry(mt, tk)
        h = dict(b.h_cfg, alpha=0.85, adaptive_alpha=True, margin_gate=True, margin_tau=0.08, margin_rank_gap=6)
        mh, rh, _ = evaluate_hybrid_config(sv, b.ql, gl, b.q_ll, gll, b.qf, gf, b.g_cfg, h, b.q_cfg,
                                           precomputed=dict(matcher=mt, topk_idx=tk, s_l_topk=sl))
        out['%dpct' % int(100 * frac)] = OrderedDict(
            n_gallery=int(len(keep)), locations_kept_of_queries=int(len(np.intersect1d(np.unique(b.ql), keep_cls))),
            visual=compact(mv), hybrid_mg=compact(mh, {'mcnemar': mcnemar(rv['top1_correct'], rh['top1_correct'])}))
        print('  {:.0%}: visual {:.2f} hybrid {:.2f}'.format(frac, 100 * mv['recall@1'], 100 * mh['recall@1']), flush=True)
    return OrderedDict(sparse_gallery_cm5=out)


class Context(object):
    def __init__(self, args):
        self.args = args
        cfg = load_config(os.path.join(ROOT, 'configs', 'vit_lebesgue_segformer.yaml'))
        self.g_cfg = geometry_config(cfg.get('geometry'))
        self.h_cfg = hybrid_config(cfg.get('hybrid'))
        self.q_cfg = dict(QUALITY_DEFAULTS)
        self.q_cfg.update(cfg.get('quality') or {})
        self.models = OrderedDict()
        if args.m0_features:
            self.models['M0'] = args.m0_features
        self.models['M4'] = args.m4_features
        self._raw, self._bench = None, {}

    def bench(self, name):
        if self._raw is None:
            self._raw = (parse_gps_file(os.path.join(self.args.data_root, 'Dense_GPS_ALL.txt')),
                         GeometryFeatures.load(os.path.join(self.args.geom_cache, 'query_drone.npz')),
                         GeometryFeatures.load(os.path.join(self.args.geom_cache, 'gallery_satellite.npz')))
        if name not in self._bench:
            self._bench[name] = Bench(self.models[name], *self._raw, self.g_cfg, self.h_cfg, self.q_cfg)
        return self._bench[name]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_root', default=os.environ.get('DENSEUAV_DATA_ROOT', ''), help='contains Dense_GPS_ALL.txt')
    ap.add_argument('--m4_features', default=os.path.join(ROOT, 'results', 'M4', 'pytorch_result_1.mat'))
    ap.add_argument('--m0_features', default=os.environ.get('DENSEUAV_M0_MAT', ''))
    ap.add_argument('--geom_cache', default=os.path.join(ROOT, 'cache', 'geometry', 'segformer_loveda_a5'))
    ap.add_argument('--sections', default=','.join(SECTIONS))
    ap.add_argument('--merge', nargs='*', default=None, help='merge section files instead of computing')
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'report_metrics_final.json'))
    args = ap.parse_args(argv)

    results = OrderedDict()
    if args.merge is not None:
        for part in args.merge:
            with open(part, encoding='utf-8') as f:
                results.update(json.load(f, object_pairs_hook=OrderedDict))
    else:
        if not args.data_root:
            ap.error('Please pass --data_root or set DENSEUAV_DATA_ROOT.')
        ctx = Context(args)
        for name in [x.strip() for x in args.sections.split(',') if x.strip()]:
            t0 = time.time()
            print('[{}]'.format(name), flush=True)
            results.update(globals()['section_' + name](ctx))
            print('[{}] {:.0f}s'.format(name, time.time() - t0), flush=True)
    payload = json.dumps(results, indent=2, ensure_ascii=False)
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write(payload)
    print('Saved', args.out)


if __name__ == '__main__':
    main()
