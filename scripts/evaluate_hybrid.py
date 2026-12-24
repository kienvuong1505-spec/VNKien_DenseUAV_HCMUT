# -*- coding: utf-8 -*-
"""Stage 3: Evaluate Hybrid ViT + Lebesgue Building Descriptor retrieval and run ablations (A0-A7).

Single run:
    python scripts/evaluate_hybrid.py \
        --features results/B3/pytorch_result_1.mat \
        --geometry cache/geometry/segformer_loveda \
        --gps <DenseUAV>/Dense_GPS_ALL.txt \
        --config configs/vit_lebesgue_hybrid.yaml \
        --out results/hybrid_eval

Full ablation suite (A0..A7 + alpha scan + partitions + weights + anchors + rotations + sparse gallery):
    python scripts/evaluate_hybrid.py \
        --features results/B3/pytorch_result_1.mat \
        --geometry cache/geometry/segformer_loveda \
        --gps <DenseUAV>/Dense_GPS_ALL.txt \
        --config configs/vit_lebesgue_hybrid.yaml \
        --ablation all \
        --out results/hybrid_ablation

Strict evaluation protocol (Section 17):
* Query GPS is NEVER used during inference (only at the end to compute SDM@K and metre error).
* alpha and margin_tau are selected out of fold, never on the queries they are scored on.  Folds are
  cut between campuses (leave-one-campus-out in this script, see tool/spatial_cv.py): grid neighbours
  are only 20 m apart, so a random split by location ID would leak.
* Reported numbers use campus_cross_validation() (mean of the three 2 + 2 campus cuts).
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tool.config import load_config, add_config_args, deep_merge  # noqa: E402
from tool.retrieval_metrics import (load_vit_features, parse_gps_file, positions_for_labels,  # noqa: E402
                                    evaluate_ranking, scalar_metrics, mcnemar, fmt_pct, top1_error_m)
from tool.spatial_cv import (campus_clusters, campus_pair_folds, campus_loo_folds, location_folds,  # noqa: E402
                             check_folds)
from models.geometry.pipeline import GeometryFeatures, geometry_config  # noqa: E402
from models.geometry.geometric_matching import GeometryMatcher  # noqa: E402
from models.geometry.quality import DEFAULTS as QUALITY_DEFAULTS  # noqa: E402
from models.hybrid.hybrid_similarity import (vit_similarity, topk_indices, calibrate, hybrid_score,  # noqa: E402
                                             rerank_topk, full_ranking_after_rerank, topk_coverage)
from models.hybrid.confidence_fusion import (pair_confidence, effective_alpha, fallback_report,  # noqa: E402
                                             vit_margin, margin_gate_weight)

DEFAULT_HYBRID = dict(
    enabled=True,
    mode='rerank',              # rerank | full
    alpha=0.5,
    top_k=20,
    adaptive_alpha=False,
    margin_gate=False,          # Margin-Gated Tie-Breaking: only rerank queries with small ViT margin
    margin_tau=0.08,            # threshold on vit_margin(s_v_topk, rank_gap=margin_rank_gap)
    margin_rank_gap=6,          # DenseUAV has ~6 satellite zoom crops per location
    margin_soft_width=0.0,      # 0 = hard tie-breaker gate; >0 = smooth sigmoid gate
    calibration='zscore_topk',  # none | zscore_topk | minmax_topk | global
    combine='product',          # product | min | query
    hard_gate=0.0,
)
ALPHA_GRID = (0.0, 0.25, 0.5, 0.75, 0.85, 0.90, 0.95, 1.0)
MARGIN_ALPHA_GRID = (0.55, 0.70, 0.80, 0.85, 0.90, 0.93, 0.96, 1.0)
MARGIN_TAU_GRID = (0.05, 0.07, 0.09, 0.11, 0.14, float('inf'))


def hybrid_config(cfg=None, **overrides):
    out = dict(DEFAULT_HYBRID)
    out.update({k: v for k, v in (cfg or {}).items() if v is not None})
    out.update(overrides)
    return out


def align_dataset(vit_data, q_feats, g_feats, allow_subset=False):
    """Align ViT features with cached GeometryFeatures by image path key."""
    if allow_subset:
        q_have = set(q_feats.keys)
        g_have = set(g_feats.keys)
        q_keep = [i for i, k in enumerate(vit_data['query_key']) if k in q_have]
        g_keep = [i for i, k in enumerate(vit_data['gallery_key']) if k in g_have]
        if not q_keep or not g_keep:
            raise ValueError("no overlapping keys between ViT features and geometry cache")
        vit_data = dict(
            query_f=vit_data['query_f'][q_keep],
            query_label=vit_data['query_label'][q_keep],
            query_key=[vit_data['query_key'][i] for i in q_keep],
            gallery_f=vit_data['gallery_f'][g_keep],
            gallery_label=vit_data['gallery_label'][g_keep],
            gallery_key=[vit_data['gallery_key'][i] for i in g_keep],
        )
    q_idx = q_feats.align(vit_data['query_key'])
    g_idx = g_feats.align(vit_data['gallery_key'])
    return vit_data, q_feats.take(q_idx), g_feats.take(g_idx)


def compute_topk_geometry(matcher, topk_idx):
    """Compute s_L(q, g) and optimal shifts for every query against its ViT Top-K candidates."""
    Q, K = topk_idx.shape
    s_l = np.zeros((Q, K), dtype=np.float64)
    shifts = np.zeros((Q, K), dtype=np.float64)
    for qi in range(Q):
        s_l[qi], shifts[qi], _ = matcher.similarity(qi, topk_idx[qi])
    return s_l, shifts


def evaluate_vit_only(sim_v, topk_idx, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats, q_cfg, max_rank=100):
    """A0: pure ViT baseline."""
    t0 = time.time()
    rank = topk_indices(sim_v, min(max_rank, sim_v.shape[1]))
    dt = time.time() - t0
    res = evaluate_ranking(rank, q_labels, g_labels, q_ll, g_ll,
                           recall_ks=(1, 5, 10), sdm_ks=(1, 3, 5, 10), ma_thresholds=(5, 10, 20, 50, 100))
    out = scalar_metrics(res)
    building_lo = float(q_cfg.get('building_lo', 0.01))
    q_valid_mask = (np.asarray(q_feats.n_polygons) >= 1) & (np.asarray(q_feats.building_ratio) >= building_lo)
    g_valid_mask = (np.asarray(g_feats.n_polygons) >= 1) & (np.asarray(g_feats.building_ratio) >= building_lo)
    out.update(
        mode='vit_only',
        alpha=1.0,
        top_k=int(topk_idx.shape[1]),
        topk_coverage=topk_coverage(topk_idx, q_labels, g_labels),
        valid_mask_rate_query=float(np.mean(q_valid_mask)),
        valid_mask_rate_gallery=float(np.mean(g_valid_mask)),
        query_anchor_fallback_rate=0.0,
        gallery_anchor_fallback_rate=0.0,
        query_geometry_off_rate=1.0,
        pair_geometry_off_rate=1.0,
        mean_pair_confidence=0.0,
        inference_time_s=round(dt, 4),
        ms_per_query=round(1000.0 * dt / max(1, len(q_labels)), 3),
        validated_segmenter=bool(q_feats.meta.get('validated', False) and g_feats.meta.get('validated', False)),
    )
    return out, res, rank


def evaluate_hybrid_config(sim_v, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats, g_cfg, h_cfg, q_cfg,
                           max_rank=100, precomputed=None):
    """Run one hybrid or geometry-only configuration and return (metrics_dict, full_res_dict, rank_idx)."""
    t0 = time.time()
    Q, G = sim_v.shape
    max_r = min(max_rank, G)
    K = min(int(h_cfg['top_k']), G)
    building_lo = float(q_cfg.get('building_lo', 0.01))
    q_valid_mask = (np.asarray(q_feats.n_polygons) >= 1) & (np.asarray(q_feats.building_ratio) >= building_lo)
    g_valid_mask = (np.asarray(g_feats.n_polygons) >= 1) & (np.asarray(g_feats.building_ratio) >= building_lo)

    if precomputed is not None and precomputed.get('matcher') is not None:
        matcher = precomputed['matcher']
    else:
        matcher = GeometryMatcher(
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
            scale_search=g_cfg.get('scale_search', False),
            multi_agg=g_cfg.get('multi_agg', 'conf_mean'),
        )

    topk_idx = precomputed['topk_idx'] if (precomputed and 'topk_idx' in precomputed) else topk_indices(sim_v, K)
    cov = topk_coverage(topk_idx, q_labels, g_labels)
    rel_q = np.asarray(q_feats.reliability, dtype=np.float64)
    rel_g_all = np.asarray(g_feats.reliability, dtype=np.float64)

    mode = h_cfg['mode']
    alpha = h_cfg['alpha']
    m_gate = np.ones(Q, dtype=np.float64)

    if mode == 'full':
        if precomputed is not None and 'sim_l_full' in precomputed:
            sim_l = precomputed['sim_l_full']
        else:
            sim_l = matcher.similarity_matrix(np.arange(Q), np.arange(G))
        if float(np.max(alpha)) == 0.0:
            # Pure Lebesgue geometry retrieval across the entire gallery
            rank = topk_indices(sim_l, max_r)
            c_mat = pair_confidence(rel_q, rel_g_all[None, :], combine=h_cfg['combine'], hard_gate=h_cfg['hard_gate'])
        else:
            cal_mode = h_cfg['calibration']
            if cal_mode == 'zscore_topk':
                v_cal = calibrate(sim_v, 'zscore_topk')
                l_cal = calibrate(sim_l, 'zscore_topk')
            elif cal_mode == 'minmax_topk':
                v_cal = calibrate(sim_v, 'minmax_topk')
                l_cal = calibrate(sim_l, 'minmax_topk')
            else:
                v_cal = sim_v.astype(np.float64)
                l_cal = sim_l.astype(np.float64)
            if h_cfg.get('adaptive_alpha', False):
                c_mat = pair_confidence(rel_q, rel_g_all[None, :], combine=h_cfg['combine'], hard_gate=h_cfg['hard_gate'])
                a_eff = effective_alpha(alpha, c_mat)
            else:
                c_mat = np.ones((Q, G), dtype=np.float64)
                a_eff = alpha
            fused = hybrid_score(v_cal, l_cal, a_eff)
            rank = topk_indices(fused, max_r)
    elif mode == 'rerank':
        s_v_topk = np.take_along_axis(sim_v, topk_idx, axis=1)
        if precomputed is not None and 's_l_topk' in precomputed:
            s_l_topk = precomputed['s_l_topk']
        else:
            s_l_topk, _ = compute_topk_geometry(matcher, topk_idx)
        rel_g_topk = rel_g_all[topk_idx]
        c_mat = pair_confidence(rel_q, rel_g_topk, combine=h_cfg['combine'], hard_gate=h_cfg['hard_gate'])
        use_adapt = bool(h_cfg.get('adaptive_alpha', False))
        use_mgate = bool(h_cfg.get('margin_gate', False))
        m_gate = (margin_gate_weight(s_v_topk, h_cfg.get('margin_tau', 0.08),
                                     rank_gap=h_cfg.get('margin_rank_gap', 6),
                                     soft_width=h_cfg.get('margin_soft_width', 0.0))
                  if use_mgate else np.ones(Q, dtype=np.float64))
        if use_adapt or use_mgate:
            c_eff = (c_mat if use_adapt else np.ones_like(c_mat)) * m_gate[:, None]
            a_eff = effective_alpha(alpha, c_eff)
        else:
            a_eff = alpha
        new_topk, _ = rerank_topk(s_v_topk, s_l_topk, topk_idx, alpha=a_eff, calibration=h_cfg['calibration'])
        rank = full_ranking_after_rerank(sim_v, new_topk, max_rank=max_r)
    else:
        raise ValueError("hybrid.mode must be 'rerank' or 'full'")

    dt = time.time() - t0
    res = evaluate_ranking(rank, q_labels, g_labels, q_ll, g_ll,
                           recall_ks=(1, 5, 10), sdm_ks=(1, 3, 5, 10), ma_thresholds=(5, 10, 20, 50, 100))
    out = scalar_metrics(res)
    fb = fallback_report(matcher.q_fallback, rel_q, c_mat)
    out.update(fb)
    out.update(
        mode=mode,
        alpha=float(np.mean(alpha)),
        adaptive_alpha=bool(h_cfg.get('adaptive_alpha', False)),
        margin_gate=bool(h_cfg.get('margin_gate', False)),
        margin_tau=float(h_cfg['margin_tau']) if (h_cfg.get('margin_gate', False) and h_cfg.get('margin_tau') is not None
                                                  and np.isfinite(float(h_cfg['margin_tau']))) else None,
        gated_query_rate=float(np.mean(m_gate > 1e-3)) if h_cfg.get('margin_gate', False) else 1.0,
        scale_search=bool(g_cfg.get('scale_search', False) and len(matcher.g_scales) > 1),
        scales=[float(x) for x in matcher.g_scales],
        calibration=h_cfg['calibration'],
        top_k=int(K),
        topk_coverage=cov,
        num_rings=int(g_cfg['num_rings']),
        num_sectors=int(g_cfg['num_sectors']),
        weight_function=g_cfg['weight_function'],
        normalization=g_cfg['normalization'],
        anchor_mode=g_cfg['anchor_mode'],
        rotation_mode=matcher.rotation_mode,
        valid_mask_rate_query=float(np.mean(q_valid_mask)),
        valid_mask_rate_gallery=float(np.mean(g_valid_mask)),
        gallery_anchor_fallback_rate=float(np.mean(matcher.g_fallback)),
        inference_time_s=round(dt, 4),
        ms_per_query=round(1000.0 * dt / max(1, Q), 3),
        validated_segmenter=bool(q_feats.meta.get('validated', False) and g_feats.meta.get('validated', False)),
    )
    return out, res, rank


def _top1_table(top1_idx, q_labels, g_labels, q_ll, g_ll):
    """Per-query (hit, SDM@1, error in metres) of a Top-1 list; their fold means select parameters."""
    rank = np.asarray(top1_idx).reshape(-1, 1)
    hit = (g_labels[rank[:, 0]] == np.asarray(q_labels))
    q32, g32 = np.asarray(q_ll, dtype=np.float32), np.asarray(g_ll, dtype=np.float32)
    diff = g32[rank[:, 0]] - q32
    with np.errstate(over='ignore'):                               # far misses: exp -> inf, SDM -> 0
        sdm1 = 1.0 / np.exp(np.sqrt((diff * diff).sum(axis=1)) * np.float32(5e3))
    return hit, sdm1.astype(np.float64), top1_error_m(rank, q_ll, g_ll)


def _select_on_complement(folds, table, tie_break=None):
    """For every fold pick the configuration that is best on the OTHER queries.

    Criterion: highest R@1, then highest SDM@1, then lowest mean error, then ``tie_break(cfg)``,
    then the first configuration of the grid.
    """
    chosen = []
    for m in folds:
        tune = ~m if (~m).any() else m
        chosen.append(max(table, key=lambda cfg: (
            float(table[cfg][0][tune].mean()), float(table[cfg][1][tune].mean()),
            -float(table[cfg][2][tune].mean())) + (tuple(tie_break(cfg)) if tie_break else ())))
    return chosen


def _fold_summary(folds, chosen):
    rows = []
    for m, (a, tau) in zip(folds, chosen):
        rows.append(dict(n_scored=int(m.sum()), n_tuned=int((~m).sum()), alpha=float(a),
                         margin_tau=float(tau) if (tau is not None and np.isfinite(tau)) else None))
    return rows


def _oof_common(q_feats, g_feats, g_cfg, h_cfg, q_cfg, rel_q, conf, topk_idx, q_labels, g_labels, dt):
    building_lo = float(q_cfg.get('building_lo', 0.01))
    q_valid_mask = (np.asarray(q_feats.n_polygons) >= 1) & (np.asarray(q_feats.building_ratio) >= building_lo)
    g_valid_mask = (np.asarray(g_feats.n_polygons) >= 1) & (np.asarray(g_feats.building_ratio) >= building_lo)
    return dict(
        calibration=h_cfg['calibration'],
        top_k=int(topk_idx.shape[1]),
        topk_coverage=topk_coverage(topk_idx, q_labels, g_labels),
        num_rings=int(g_cfg['num_rings']),
        num_sectors=int(g_cfg['num_sectors']),
        weight_function=g_cfg['weight_function'],
        normalization=g_cfg['normalization'],
        anchor_mode=g_cfg['anchor_mode'],
        rotation_mode=g_cfg['rotation_mode'] if g_cfg.get('rotation_search', True) else 'none',
        valid_mask_rate_query=float(np.mean(q_valid_mask)),
        valid_mask_rate_gallery=float(np.mean(g_valid_mask)),
        query_anchor_fallback_rate=float(np.mean(q_feats.fallback)),
        gallery_anchor_fallback_rate=float(np.mean(g_feats.fallback)),
        query_geometry_off_rate=float(np.mean(rel_q <= 1e-3)),
        pair_geometry_off_rate=float(np.mean(conf <= 1e-3)),
        mean_pair_confidence=float(np.mean(conf)),
        inference_time_s=round(dt, 4),
        ms_per_query=round(1000.0 * dt / max(1, len(q_labels)), 3),
        validated_segmenter=bool(q_feats.meta.get('validated', False) and g_feats.meta.get('validated', False)),
    )


def tune_alpha_out_of_fold(sim_v, topk_idx, s_l_topk, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats,
                           g_cfg, h_cfg, q_cfg, alphas=ALPHA_GRID, seed=666, max_rank=100, folds=None,
                           table=None):
    """Out-of-fold alpha selection: every query is scored with an alpha chosen on the other folds.

    folds : list of boolean masks [Q] that partition the queries (see tool/spatial_cv.py).
            Use campus folds for reported numbers.  None = former random split by location ID,
            which leaves 20 m neighbours on both sides and is kept only as a reference.
    table : optional dict reused between calls that share scores and grid (filled on first use).
    Returns (out_metrics, full_res, combined_rank).
    """
    t0 = time.time()
    Q = len(q_labels)
    max_r = min(max_rank, sim_v.shape[1])
    folds = check_folds(location_folds(q_labels, seed) if folds is None else folds, Q)

    s_v_topk = np.take_along_axis(sim_v, topk_idx, axis=1)
    rel_q = np.asarray(q_feats.reliability, dtype=np.float64)
    rel_g_topk = np.asarray(g_feats.reliability, dtype=np.float64)[topk_idx]
    c_mat = pair_confidence(rel_q, rel_g_topk, combine=h_cfg['combine'], hard_gate=h_cfg['hard_gate'])
    use_adapt = bool(h_cfg.get('adaptive_alpha', False))

    table = {} if table is None else table
    for a in alphas:
        if a not in table:
            new_tk, _ = rerank_topk(s_v_topk, s_l_topk, topk_idx,
                                    alpha=effective_alpha(a, c_mat) if use_adapt else a,
                                    calibration=h_cfg['calibration'])
            table[a] = _top1_table(new_tk[:, 0], q_labels, g_labels, q_ll, g_ll)
    chosen = _select_on_complement(folds, OrderedDict((a, table[a]) for a in alphas))

    alpha_per_query = np.zeros((Q, 1), dtype=np.float64)
    for m, a in zip(folds, chosen):
        alpha_per_query[m] = a
    if use_adapt:
        alpha_per_query = 1.0 - (1.0 - alpha_per_query) * c_mat
    new_topk, _ = rerank_topk(s_v_topk, s_l_topk, topk_idx, alpha=alpha_per_query,
                              calibration=h_cfg['calibration'])
    rank = full_ranking_after_rerank(sim_v, new_topk, max_rank=max_r)
    dt = time.time() - t0
    res = evaluate_ranking(rank, q_labels, g_labels, q_ll, g_ll,
                           recall_ks=(1, 5, 10), sdm_ks=(1, 3, 5, 10), ma_thresholds=(5, 10, 20, 50, 100))
    out = scalar_metrics(res)
    out.update(_oof_common(q_feats, g_feats, g_cfg, h_cfg, q_cfg, rel_q, c_mat, topk_idx, q_labels, g_labels, dt))
    out.update(
        mode='rerank_oof_tuned',
        alpha=float(np.mean(chosen)),
        folds=_fold_summary(folds, [(a, None) for a in chosen]),
        adaptive_alpha=use_adapt,
    )
    if len(folds) == 2:                       # parameter CHOSEN on fold A is the one applied to fold B
        out.update(alpha_fold_a=float(chosen[1]), alpha_fold_b=float(chosen[0]))
    return out, res, rank


def tune_margin_alpha_out_of_fold(sim_v, topk_idx, s_l_topk, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats,
                                  g_cfg, h_cfg, q_cfg, alphas=MARGIN_ALPHA_GRID, taus=MARGIN_TAU_GRID,
                                  seed=666, max_rank=100, folds=None, table=None):
    """Out-of-fold joint (alpha, margin_tau) selection; ``folds`` as in tune_alpha_out_of_fold.

    Queries with vit_margin(s_v_topk, rank_gap) > tau keep the pure ViT order (alpha_eff = 1.0).
    Ties are broken conservatively: higher alpha first, then tighter tau.
    """
    t0 = time.time()
    Q = len(q_labels)
    max_r = min(max_rank, sim_v.shape[1])
    folds = check_folds(location_folds(q_labels, seed) if folds is None else folds, Q)

    s_v_topk = np.take_along_axis(sim_v, topk_idx, axis=1)
    rel_q = np.asarray(q_feats.reliability, dtype=np.float64)
    rel_g_topk = np.asarray(g_feats.reliability, dtype=np.float64)[topk_idx]
    c_mat = pair_confidence(rel_q, rel_g_topk, combine=h_cfg['combine'], hard_gate=h_cfg['hard_gate'])
    use_adapt = bool(h_cfg.get('adaptive_alpha', True))
    base_c = c_mat if use_adapt else np.ones_like(c_mat)
    rank_gap = int(h_cfg.get('margin_rank_gap', 6))
    soft_w = float(h_cfg.get('margin_soft_width', 0.0))
    gates_by_tau = {
        tau: margin_gate_weight(s_v_topk, tau, rank_gap=rank_gap, soft_width=soft_w)
        for tau in taus
    }

    grid = [(a, tau) for a in alphas for tau in taus]
    table = {} if table is None else table
    for a, tau in grid:
        if (a, tau) not in table:
            a_eff = effective_alpha(a, base_c * gates_by_tau[tau][:, None])
            new_tk, _ = rerank_topk(s_v_topk, s_l_topk, topk_idx, alpha=a_eff, calibration=h_cfg['calibration'])
            table[(a, tau)] = _top1_table(new_tk[:, 0], q_labels, g_labels, q_ll, g_ll)
    chosen = _select_on_complement(
        folds, OrderedDict((cfg, table[cfg]) for cfg in grid),
        tie_break=lambda cfg: (float(cfg[0]), -float(cfg[1]) if np.isfinite(cfg[1]) else -999.0))

    alpha_per_q = np.zeros(Q, dtype=np.float64)
    m_gate_oof = np.zeros(Q, dtype=np.float64)
    for m, (a, tau) in zip(folds, chosen):
        alpha_per_q[m] = a
        m_gate_oof[m] = gates_by_tau[tau][m]
    c_eff = base_c * m_gate_oof[:, None]
    new_topk, _ = rerank_topk(s_v_topk, s_l_topk, topk_idx, alpha=effective_alpha(alpha_per_q[:, None], c_eff),
                              calibration=h_cfg['calibration'])
    rank = full_ranking_after_rerank(sim_v, new_topk, max_rank=max_r)
    dt = time.time() - t0
    res = evaluate_ranking(rank, q_labels, g_labels, q_ll, g_ll,
                           recall_ks=(1, 5, 10), sdm_ks=(1, 3, 5, 10), ma_thresholds=(5, 10, 20, 50, 100))
    out = scalar_metrics(res)
    tau_finite = [float(t) for _, t in chosen if np.isfinite(t)]
    g_scales = list(g_feats.meta.get('scales', [1.0])) if g_cfg.get('scale_search', False) else [1.0]
    out.update(_oof_common(q_feats, g_feats, g_cfg, h_cfg, q_cfg, rel_q, c_eff, topk_idx, q_labels, g_labels, dt))
    out.update(
        mode='rerank_margin_oof_tuned',
        alpha=float(np.mean([a for a, _ in chosen])),
        folds=_fold_summary(folds, chosen),
        margin_gate=True,
        margin_tau=float(np.mean(tau_finite)) if tau_finite else None,
        margin_rank_gap=rank_gap,
        gated_query_rate=float(np.mean(m_gate_oof > 1e-3)),
        adaptive_alpha=use_adapt,
        scale_search=bool(g_cfg.get('scale_search', False) and len(g_scales) > 1),
        scales=[float(x) for x in g_scales],
    )
    if len(folds) == 2:                       # parameter CHOSEN on fold A is the one applied to fold B
        (a_b, t_b), (a_a, t_a) = chosen
        out.update(alpha_fold_a=float(a_a), alpha_fold_b=float(a_b),
                   margin_tau_fold_a=float(t_a) if np.isfinite(t_a) else None,
                   margin_tau_fold_b=float(t_b) if np.isfinite(t_b) else None)
    return out, res, rank


CAMPUS_CV_KEYS = ('recall@1', 'recall@5', 'recall@10', 'sdm@1', 'sdm@3', 'sdm@5', 'sdm@10',
                  'ma@5m', 'ma@10m', 'ma@20m', 'ma@50m', 'ma@100m', 'mean_error_m', 'gated_query_rate')


def campus_cross_validation(sim_v, topk_idx, s_l_topk, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats,
                            g_cfg, h_cfg, q_cfg, alphas=MARGIN_ALPHA_GRID, taus=None, reference=True):
    """Reported protocol: hyper-parameters are chosen on two campuses and scored on the other two.

    The four test campuses can be cut 2 + 2 in three ways.  All three are run and the reported value
    is their mean, so no cut is hand-picked.  ``taus`` = None tunes alpha only; a grid also tunes the
    margin gate.  ``reference`` adds leave-one-campus-out and the former random split by location ID.

    Returns (summary, ranks): summary['mean'] (metrics averaged over the cuts), summary['pairings'],
    summary['p_range'], and ranks[name] = ranking of each protocol.
    """
    groups = campus_clusters(q_ll)
    hit0 = (g_labels[topk_idx[:, 0]] == np.asarray(q_labels))
    table = {}

    def _run(folds):
        args = (sim_v, topk_idx, s_l_topk, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats, g_cfg, h_cfg, q_cfg)
        if taus is None:
            out, res, rank = tune_alpha_out_of_fold(*args, alphas=alphas, folds=folds, table=table)
        else:
            out, res, rank = tune_margin_alpha_out_of_fold(*args, alphas=alphas, taus=taus, folds=folds, table=table)
        mc = mcnemar(hit0, res['top1_correct'])
        row = OrderedDict((k, out[k]) for k in CAMPUS_CV_KEYS if k in out)
        row.update(folds=out['folds'], gained=mc['b_only'], lost=mc['a_only'], p_value=mc['p_value'])
        return row, rank

    ranks, pairings = OrderedDict(), OrderedDict()
    for name, folds in campus_pair_folds(groups).items():
        pairings[name], ranks[name] = _run(folds)
    first = next(iter(pairings.values()))
    ps = [r['p_value'] for r in pairings.values()]
    summary = OrderedDict(
        campus_sizes=np.bincount(groups).tolist(),
        mean=OrderedDict((k, float(np.mean([r[k] for r in pairings.values()]))) for k in CAMPUS_CV_KEYS if k in first),
        delta_recall1_pct=float(100.0 * (np.mean([r['recall@1'] for r in pairings.values()]) - hit0.mean())),
        p_range=[float(min(ps)), float(max(ps))],
        pairings=pairings,
    )
    if reference:
        summary['leave_one_campus_out'], ranks['leave_one_campus_out'] = _run(campus_loo_folds(groups))
        summary['random_location_split'], ranks['random_location_split'] = _run(None)
    return summary, ranks


def attach_comparison(out, res, base_out, base_res):
    """Add delta metrics and exact McNemar test against A0 baseline."""
    out['delta_recall@1_pct'] = round(100.0 * (out['recall@1'] - base_out['recall@1']), 2)
    out['delta_sdm@1_pct'] = round(100.0 * (out['sdm@1'] - base_out['sdm@1']), 2)
    out['delta_mean_error_m'] = round(out['mean_error_m'] - base_out['mean_error_m'], 2)
    mc = mcnemar(base_res['top1_correct'], res['top1_correct'])
    out['mcnemar_vs_A0'] = dict(gained=mc['b_only'], lost=mc['a_only'], p_value=mc['p_value'])
    return out


def format_markdown_table(rows):
    headers = ['ID', 'Model / Config', 'R@1 (%)', 'ΔR@1', 'R@5 (%)', 'R@10 (%)', 'SDM@1 (%)', 'SDM@5 (%)',
               'MA@5m (%)', 'MA@10m (%)', 'MA@20m (%)', 'Mean Err (m)', 'Med Err (m)', 'Fallback (%)', 'ms/q']
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    for r in rows:
        m = r['metrics']
        d_r1 = m.get('delta_recall@1_pct', 0.0)
        d_str = ('+{:.2f}'.format(d_r1) if d_r1 >= 0 else '{:.2f}'.format(d_r1)) if r['id'] != 'A0' else '—'
        lines.append('| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {:.2f} | {:.2f} | {:.1f} | {:.2f} |'.format(
            r['id'], r['title'],
            fmt_pct(m['recall@1']), d_str, fmt_pct(m['recall@5']), fmt_pct(m['recall@10']),
            fmt_pct(m['sdm@1']), fmt_pct(m['sdm@5']),
            fmt_pct(m['ma@5m']), fmt_pct(m['ma@10m']), fmt_pct(m['ma@20m']),
            m['mean_error_m'], m['median_error_m'],
            100.0 * m.get('query_anchor_fallback_rate', 0.0),
            m.get('ms_per_query', 0.0)
        ))
    return '\n'.join(lines)


def write_ablation_outputs(out_dir, rows, extra_sections=None):
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'ablation_table.csv')
    fieldnames = ['id', 'title', 'recall@1', 'delta_recall@1_pct', 'recall@5', 'recall@10',
                  'sdm@1', 'sdm@5', 'ma@5m', 'ma@10m', 'ma@20m', 'mean_error_m', 'median_error_m',
                  'topk_coverage', 'valid_mask_rate_query', 'query_anchor_fallback_rate',
                  'pair_geometry_off_rate', 'inference_time_s', 'ms_per_query', 'validated_segmenter']
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            row_dict = dict(id=r['id'], title=r['title'])
            row_dict.update(r['metrics'])
            w.writerow(row_dict)

    md_lines = ['# Hybrid ViT + Lebesgue Building Descriptor — Ablation Results\n',
                format_markdown_table(rows), '']
    for sec_title, sec_rows in (extra_sections or []):
        md_lines.extend(['\n## {}\n'.format(sec_title), format_markdown_table(sec_rows), ''])
    md_path = os.path.join(out_dir, 'ablation_table.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md_lines))


def run_ablation_suite(sim_v, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats, g_cfg, h_cfg, q_cfg,
                       max_rank=100, include_full_a1=True, include_grids=True):
    """Run mandatory experiments A0..A7 plus parameter ablations."""
    K = min(int(h_cfg['top_k']), sim_v.shape[1])
    topk_idx = topk_indices(sim_v, K)

    # A0: ViT Baseline
    m_a0, res_a0, _ = evaluate_vit_only(sim_v, topk_idx, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats, q_cfg, max_rank)
    rows = [dict(id='A0', title='ViT baseline (alpha=1.0)', metrics=m_a0)]
    groups = campus_clusters(q_ll)                 # tuned rows are scored leave-one-campus-out
    cv_folds = campus_loo_folds(groups) if len(np.unique(groups)) > 1 else None

    # Default single-scale matcher (nearest_vertex, circular_shift, linear, 3x8) for isolated ablations A1..A7
    base_g = dict(g_cfg, anchor_mode='nearest_vertex', rotation_mode='circular_shift', rotation_search=True,
                  weight_function='linear', num_rings=3, num_sectors=8, scale_search=False)
    base_h = dict(h_cfg, margin_gate=False)
    matcher_default = GeometryMatcher(q_feats, g_feats, **base_g)
    s_l_default, _ = compute_topk_geometry(matcher_default, topk_idx)
    pre_default = dict(matcher=matcher_default, topk_idx=topk_idx, s_l_topk=s_l_default)

    # A1: Lebesgue only (alpha=0.0)
    h_a1 = dict(base_h, mode='full' if include_full_a1 else 'rerank', alpha=0.0, adaptive_alpha=False)
    m_a1, res_a1, _ = evaluate_hybrid_config(sim_v, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats,
                                             base_g, h_a1, q_cfg, max_rank, precomputed=pre_default)
    attach_comparison(m_a1, res_a1, m_a0, res_a0)
    rows.append(dict(id='A1', title='Lebesgue only (alpha=0.0, {})'.format(h_a1['mode']), metrics=m_a1))

    # A2: ViT + Lebesgue, alpha=0.5
    h_a2 = dict(base_h, mode='rerank', alpha=0.5, adaptive_alpha=False)
    m_a2, res_a2, _ = evaluate_hybrid_config(sim_v, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats,
                                             base_g, h_a2, q_cfg, max_rank, precomputed=pre_default)
    attach_comparison(m_a2, res_a2, m_a0, res_a0)
    rows.append(dict(id='A2', title='ViT + Lebesgue (alpha=0.5)', metrics=m_a2))

    # A3: ViT + Lebesgue, tuned alpha (out-of-fold validation)
    h_a3 = dict(base_h, mode='rerank', adaptive_alpha=False)
    m_a3, res_a3, _ = tune_alpha_out_of_fold(sim_v, topk_idx, s_l_default, q_labels, g_labels, q_ll, g_ll,
                                             q_feats, g_feats, base_g, h_a3, q_cfg, max_rank=max_rank, folds=cv_folds)
    attach_comparison(m_a3, res_a3, m_a0, res_a0)
    tuned_alpha = m_a3['alpha']
    rows.append(dict(id='A3', title='ViT + Lebesgue (OOF tuned alpha={:.2f})'.format(tuned_alpha), metrics=m_a3))

    # Use alpha=0.75 (or tuned_alpha if < 1.0 else 0.75) to isolate geometry component ablations A4..A7
    probe_alpha = tuned_alpha if 0.0 < tuned_alpha < 1.0 else 0.75

    # A4: Rotation Alignment comparison (none vs circular_shift vs interpolated)
    for rot_tag, rot_mode, rot_search in [('A4_no_rot', 'none', False),
                                          ('A4_circ', 'circular_shift', True),
                                          ('A4_interp', 'interpolated', True)]:
        g_r = dict(base_g, rotation_mode=rot_mode, rotation_search=rot_search)
        h_r = dict(base_h, mode='rerank', alpha=probe_alpha, adaptive_alpha=False)
        pre_r = pre_default if rot_mode == 'circular_shift' else dict(topk_idx=topk_idx)
        m_r, res_r, _ = evaluate_hybrid_config(sim_v, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats,
                                               g_r, h_r, q_cfg, max_rank, precomputed=pre_r)
        attach_comparison(m_r, res_r, m_a0, res_a0)
        rows.append(dict(id=rot_tag, title='Hybrid + Rotation ({}, alpha={:.2f})'.format(rot_mode, probe_alpha),
                         metrics=m_r))

    # A5: Adaptive Confidence Gating
    h_a5 = dict(base_h, mode='rerank', alpha=probe_alpha, adaptive_alpha=True)
    m_a5, res_a5, _ = evaluate_hybrid_config(sim_v, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats,
                                             base_g, h_a5, q_cfg, max_rank, precomputed=pre_default)
    attach_comparison(m_a5, res_a5, m_a0, res_a0)
    rows.append(dict(id='A5', title='Hybrid + Adaptive Confidence (alpha={:.2f})'.format(probe_alpha), metrics=m_a5))

    # A6: Anchor Selection (image_center vs nearest_vertex vs multi_anchor)
    for anc_tag, anc_mode in [('A6_center', 'image_center'),
                              ('A6_nearest', 'nearest_vertex'),
                              ('A6_multi', 'multi_anchor')]:
        g_a = dict(base_g, anchor_mode=anc_mode)
        h_a = dict(base_h, mode='rerank', alpha=probe_alpha, adaptive_alpha=True)
        pre_a = pre_default if anc_mode == 'nearest_vertex' else dict(topk_idx=topk_idx)
        m_a, res_a, _ = evaluate_hybrid_config(sim_v, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats,
                                               g_a, h_a, q_cfg, max_rank, precomputed=pre_a)
        attach_comparison(m_a, res_a, m_a0, res_a0)
        rows.append(dict(id=anc_tag, title='Hybrid + Anchor ({}, alpha={:.2f})'.format(anc_mode, probe_alpha),
                         metrics=m_a))

    # A7: Weight Functions f(r) (uniform, linear, exponential)
    for wf_tag, wf in [('A7_uniform', 'uniform'),
                       ('A7_linear', 'linear'),
                       ('A7_exp', 'exponential')]:
        g_w = dict(base_g, weight_function=wf)
        h_w = dict(base_h, mode='rerank', alpha=probe_alpha, adaptive_alpha=True)
        pre_w = pre_default if wf == 'linear' else dict(topk_idx=topk_idx)
        m_w, res_w, _ = evaluate_hybrid_config(sim_v, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats,
                                               g_w, h_w, q_cfg, max_rank, precomputed=pre_w)
        attach_comparison(m_w, res_w, m_a0, res_a0)
        rows.append(dict(id=wf_tag, title='Hybrid + Weight f={} (alpha={:.2f})'.format(wf, probe_alpha),
                         metrics=m_w))

    # A8: Multi-Scale Lebesgue matching across gallery zoom scales (e.g. [0.8, 1.0, 1.2])
    g_scales = list(g_feats.meta.get('scales', [1.0]))
    g_a8 = dict(base_g, scale_search=True)
    h_a8 = dict(base_h, mode='rerank', alpha=probe_alpha, adaptive_alpha=True)
    matcher_ms = GeometryMatcher(q_feats, g_feats, **g_a8)
    s_l_ms, _ = compute_topk_geometry(matcher_ms, topk_idx)
    pre_ms = dict(matcher=matcher_ms, topk_idx=topk_idx, s_l_topk=s_l_ms)
    m_a8, res_a8, _ = evaluate_hybrid_config(sim_v, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats,
                                             g_a8, h_a8, q_cfg, max_rank, precomputed=pre_ms)
    attach_comparison(m_a8, res_a8, m_a0, res_a0)
    rows.append(dict(id='A8_multiscale',
                     title='Hybrid + Multi-Scale {} (alpha={:.2f})'.format(g_scales, probe_alpha),
                     metrics=m_a8))

    # A9: Margin-Gated Tie-Breaker (single-scale, OOF joint (alpha, tau))
    h_a9 = dict(h_cfg, mode='rerank', adaptive_alpha=True, margin_gate=True)
    m_a9, res_a9, _ = tune_margin_alpha_out_of_fold(
        sim_v, topk_idx, s_l_default, q_labels, g_labels, q_ll, g_ll,
        q_feats, g_feats, base_g, h_a9, q_cfg, max_rank=max_rank, folds=cv_folds)
    attach_comparison(m_a9, res_a9, m_a0, res_a0)
    tau9_str = '{:.2f}'.format(m_a9['margin_tau']) if m_a9.get('margin_tau') is not None else 'inf'
    rows.append(dict(
        id='A9_margin',
        title='Hybrid + Margin Gate (OOF a={:.2f}, tau={}, gated={:.0f}%)'.format(
            m_a9['alpha'], tau9_str, 100.0 * m_a9.get('gated_query_rate', 0.0)),
        metrics=m_a9))

    # A10: Full Proposed Hybrid (Multi-Scale + Interpolated Rotation + Margin-Gated Adaptive OOF)
    g_prop = dict(g_cfg, anchor_mode='nearest_vertex', rotation_mode='interpolated', rotation_search=True,
                  weight_function='linear', num_rings=3, num_sectors=8, scale_search=True)
    matcher_prop = GeometryMatcher(q_feats, g_feats, **g_prop)
    s_l_prop, _ = compute_topk_geometry(matcher_prop, topk_idx)
    m_a10, res_a10, _ = tune_margin_alpha_out_of_fold(
        sim_v, topk_idx, s_l_prop, q_labels, g_labels, q_ll, g_ll,
        q_feats, g_feats, g_prop, h_a9, q_cfg, max_rank=max_rank, folds=cv_folds)
    attach_comparison(m_a10, res_a10, m_a0, res_a0)
    tau10_str = '{:.2f}'.format(m_a10['margin_tau']) if m_a10.get('margin_tau') is not None else 'inf'
    rows.append(dict(
        id='A10_proposed',
        title='Proposed (Multi-Scale + Interp + Margin Gate OOF a={:.2f}, tau={})'.format(
            m_a10['alpha'], tau10_str),
        metrics=m_a10))

    extra_sections = []
    if include_grids:
        # 1. Alpha scan [0.0, 0.25, 0.5, 0.75, 1.0]
        alpha_rows = []
        for a in (0.0, 0.25, 0.5, 0.75, 1.0):
            h_sc = dict(base_h, mode='rerank', alpha=a, adaptive_alpha=False)
            m_sc, res_sc, _ = evaluate_hybrid_config(sim_v, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats,
                                                     base_g, h_sc, q_cfg, max_rank, precomputed=pre_default)
            attach_comparison(m_sc, res_sc, m_a0, res_a0)
            alpha_rows.append(dict(id='alpha_{:.2f}'.format(a), title='Rerank Top-{} alpha={:.2f}'.format(K, a),
                                   metrics=m_sc))
        extra_sections.append(('Alpha Sensitivity Scan (Top-{} Re-ranking)'.format(K), alpha_rows))

        # 2. Ring x Sector partitions: 3x8, 3x16, 4x16
        part_rows = []
        for nr, nt in [(3, 8), (3, 16), (4, 16)]:
            g_p = dict(base_g, num_rings=nr, num_sectors=nt)
            h_p = dict(base_h, mode='rerank', alpha=probe_alpha, adaptive_alpha=True)
            pre_p = pre_default if (nr == 3 and nt == 8) else dict(topk_idx=topk_idx)
            m_p, res_p, _ = evaluate_hybrid_config(sim_v, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats,
                                                   g_p, h_p, q_cfg, max_rank, precomputed=pre_p)
            attach_comparison(m_p, res_p, m_a0, res_a0)
            part_rows.append(dict(id='grid_{}x{}'.format(nr, nt),
                                  title='Partition {}x{} ({} dims)'.format(nr, nt, nr * nt), metrics=m_p))
        extra_sections.append(('Ring-Sector Partition Ablation (3x8, 3x16, 4x16)', part_rows))

        # 3. Normalization ablation: raw, cell_average, l2
        norm_rows = []
        for nm in ('raw', 'cell_average', 'l2'):
            g_n = dict(base_g, normalization=nm)
            h_n = dict(base_h, mode='rerank', alpha=probe_alpha, adaptive_alpha=True)
            pre_n = pre_default if nm == 'raw' else dict(topk_idx=topk_idx)
            m_n, res_n, _ = evaluate_hybrid_config(sim_v, q_labels, g_labels, q_ll, g_ll, q_feats, g_feats,
                                                   g_n, h_n, q_cfg, max_rank, precomputed=pre_n)
            attach_comparison(m_n, res_n, m_a0, res_a0)
            norm_rows.append(dict(id='norm_{}'.format(nm), title='Normalization: {}'.format(nm), metrics=m_n))
        extra_sections.append(('Descriptor Normalization Ablation (raw vs cell_average vs l2)', norm_rows))

        # 4. Sparse Gallery ablation (100%, 50%, 25% of gallery classes)
        sparse_rows = []
        g_classes = np.unique(g_labels)
        rng = np.random.default_rng(666)
        perm_g = rng.permutation(g_classes)
        prop_a = m_a10['alpha'] if m_a10.get('alpha') is not None else probe_alpha
        prop_tau = m_a10['margin_tau'] if m_a10.get('margin_tau') is not None else 0.08
        for frac in (1.0, 0.5, 0.25):
            n_keep = max(1, int(round(len(perm_g) * frac)))
            keep_cls = set(perm_g[:n_keep].tolist())
            g_mask = np.array([c in keep_cls for c in g_labels], dtype=bool)
            g_idx_sub = np.flatnonzero(g_mask)
            sim_sub = sim_v[:, g_idx_sub]
            g_lab_sub = g_labels[g_idx_sub]
            g_ll_sub = g_ll[g_idx_sub]
            g_feats_sub = g_feats.take(g_idx_sub)
            k_sub = min(K, len(g_idx_sub))
            tk_sub = topk_indices(sim_sub, k_sub)
            m_v_sub, res_v_sub, _ = evaluate_vit_only(
                sim_sub, tk_sub, q_labels, g_lab_sub, q_ll, g_ll_sub, q_feats, g_feats_sub, q_cfg,
                max_rank=min(max_rank, len(g_idx_sub)))
            sparse_rows.append(dict(id='gal_{}pct_vit'.format(int(frac * 100)),
                                    title='Gallery {}% ({} imgs) — ViT only'.format(int(frac * 100), len(g_idx_sub)),
                                    metrics=m_v_sub))
            gap_sub = max(1, int(round(h_cfg.get('margin_rank_gap', 6) * frac)))
            h_s = dict(h_cfg, mode='rerank', alpha=prop_a, adaptive_alpha=True,
                       margin_gate=True, margin_tau=prop_tau, margin_rank_gap=gap_sub, top_k=k_sub)
            m_h_sub, res_h_sub, _ = evaluate_hybrid_config(
                sim_sub, q_labels, g_lab_sub, q_ll, g_ll_sub, q_feats, g_feats_sub,
                g_prop, h_s, q_cfg, max_rank=min(max_rank, len(g_idx_sub)),
                precomputed=dict(topk_idx=tk_sub))
            attach_comparison(m_h_sub, res_h_sub, m_v_sub, res_v_sub)
            sparse_rows.append(dict(id='gal_{}pct_hyb'.format(int(frac * 100)),
                                    title='Gallery {}% ({} imgs) — Hybrid'.format(int(frac * 100), len(g_idx_sub)),
                                    metrics=m_h_sub))
        extra_sections.append(('Sparse Gallery Evaluation (100%, 50%, 25% Gallery)', sparse_rows))

    return rows, extra_sections


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument('--features', required=True, help='pytorch_result_1.mat from test.py')
    ap.add_argument('--geometry', required=True, help='directory with query_drone.npz and gallery_satellite.npz')
    ap.add_argument('--gps', required=True, help='Dense_GPS_ALL.txt')
    ap.add_argument('--out', default='', help='output directory for metrics.json and ablation tables')
    ap.add_argument('--ablation', default='none', choices=['none', 'main', 'all'],
                    help="'none': single config; 'main': A0..A7; 'all': A0..A7 + alpha/partition/norm/sparse")
    ap.add_argument('--skip_full_a1', action='store_true',
                    help='evaluate A1 (Lebesgue only) on Top-K instead of full gallery for faster debug runs')
    ap.add_argument('--allow_subset', action='store_true',
                    help='allow evaluating when geometry cache has only a subset of images (debug)')
    ap.add_argument('--max_rank', default=100, type=int)
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    g_cfg = geometry_config(cfg.get('geometry'))
    h_cfg = hybrid_config(cfg.get('hybrid'))
    q_cfg = dict(QUALITY_DEFAULTS)
    q_cfg.update(cfg.get('quality') or {})

    F = load_vit_features(args.features)
    q_feats = GeometryFeatures.load(os.path.join(args.geometry, 'query_drone.npz'))
    g_feats = GeometryFeatures.load(os.path.join(args.geometry, 'gallery_satellite.npz'))
    F, q_feats, g_feats = align_dataset(F, q_feats, g_feats, allow_subset=args.allow_subset)

    gps = parse_gps_file(args.gps)
    q_ll = positions_for_labels(F['query_label'], gps)
    g_ll = positions_for_labels(F['gallery_label'], gps)
    sim_v = vit_similarity(F['query_f'], F['gallery_f'])

    if args.ablation == 'none':
        K = min(int(h_cfg['top_k']), sim_v.shape[1])
        topk_idx = topk_indices(sim_v, K)
        base_out, base_res, _ = evaluate_vit_only(
            sim_v, topk_idx, F['query_label'], F['gallery_label'], q_ll, g_ll, q_feats, g_feats, q_cfg, args.max_rank)
        if not h_cfg.get('enabled', True) or float(h_cfg.get('alpha', 1.0)) == 1.0:
            out, res, rank = base_out, base_res, topk_indices(sim_v, min(args.max_rank, sim_v.shape[1]))
        else:
            out, res, rank = evaluate_hybrid_config(
                sim_v, F['query_label'], F['gallery_label'], q_ll, g_ll, q_feats, g_feats,
                g_cfg, h_cfg, q_cfg, args.max_rank, precomputed=dict(topk_idx=topk_idx))
            attach_comparison(out, res, base_out, base_res)
        print(json.dumps(out, indent=2))
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, 'metrics.json'), 'w', encoding='utf-8') as f:
                json.dump(out, f, indent=2, ensure_ascii=False)
            np.savez_compressed(os.path.join(args.out, 'top1.npz'),
                                top1_correct=res['top1_correct'], top1_error_m=res['top1_error_m'],
                                rank=rank[:, :min(100, rank.shape[1])].astype(np.int32))
        return out

    rows, extra = run_ablation_suite(
        sim_v, F['query_label'], F['gallery_label'], q_ll, g_ll, q_feats, g_feats,
        g_cfg, h_cfg, q_cfg, max_rank=args.max_rank,
        include_full_a1=not args.skip_full_a1,
        include_grids=(args.ablation == 'all'))
    print(format_markdown_table(rows))
    for sec_title, sec_rows in extra:
        print('\n### ' + sec_title)
        print(format_markdown_table(sec_rows))

    payload = OrderedDict(
        features=os.path.abspath(args.features),
        geometry=os.path.abspath(args.geometry),
        n_query=int(sim_v.shape[0]),
        n_gallery=int(sim_v.shape[1]),
        validated_segmenter=bool(q_feats.meta.get('validated', False) and g_feats.meta.get('validated', False)),
        main_ablation=rows,
        extra_ablations=[dict(section=t, rows=r) for t, r in extra],
    )
    if args.out:
        write_ablation_outputs(args.out, rows, extra)
        with open(os.path.join(args.out, 'ablation_results.json'), 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        with open(os.path.join(args.out, 'metrics.json'), 'w', encoding='utf-8') as f:
            json.dump(rows[-1]['metrics'], f, indent=2, ensure_ascii=False)
        print('\nSaved ablation tables to', args.out)
    return payload


if __name__ == '__main__':
    main()
