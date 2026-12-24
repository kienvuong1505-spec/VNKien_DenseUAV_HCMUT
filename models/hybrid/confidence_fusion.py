# -*- coding: utf-8 -*-
"""Adaptive fusion weight from the geometry reliability (NumPy).

    alpha_eff(q, g) = 1 - (1 - alpha) * c(q, g)            c in [0, 1]

    c = 0  (mask missing / unreliable / no building support)  -> alpha_eff = 1   -> ViT only
    c = 1  (reliable geometry on both sides)                  -> alpha_eff = alpha

c(q, g) combines the reliability of the query and of the gallery candidate:
    product (default)  c = r_q * r_g
    min                c = min(r_q, r_g)
    query              c = r_q
``hard_gate`` > 0 additionally zeroes c below that value (hard fallback to ViT).

The reliabilities come from models/geometry/quality.py (no label involved).  The thresholds of the
gate must be chosen on validation data.
"""
from __future__ import division, print_function

import numpy as np

COMBINE = ('product', 'min', 'query')


def pair_confidence(rel_q, rel_g, combine='product', hard_gate=0.0):
    """rel_q [Q], rel_g [Q, K] -> c [Q, K]"""
    rq = np.clip(np.asarray(rel_q, dtype=np.float64), 0.0, 1.0)[:, None]
    rg = np.clip(np.asarray(rel_g, dtype=np.float64), 0.0, 1.0)
    if combine == 'product':
        c = rq * rg
    elif combine == 'min':
        c = np.minimum(rq, rg)
    elif combine == 'query':
        c = np.broadcast_to(rq, rg.shape).copy()
    else:
        raise ValueError("combine must be one of {}".format(COMBINE))
    if hard_gate and hard_gate > 0:
        c = np.where(c >= hard_gate, c, 0.0)
    return c


def effective_alpha(alpha, confidence):
    a = np.asarray(alpha, dtype=np.float64)
    if np.any(a < 0.0) or np.any(a > 1.0):
        raise ValueError("alpha must be in [0, 1]")
    c = np.clip(np.asarray(confidence, dtype=np.float64), 0.0, 1.0)
    if a.ndim == 1 and c.ndim == 2 and a.shape[0] == c.shape[0]:
        a = a[:, None]
    return 1.0 - (1.0 - a) * c


def vit_margin(s_v_topk, rank_gap=6):
    """Label-free ViT confidence margin [Q] across a gallery zoom-cluster of size ``rank_gap``.

    In DenseUAV each physical location has ~6 multi-scale/multi-time satellite tiles, so s_V[0] - s_V[1]
    often compares two zoom crops of the SAME location.  Comparing rank 1 against rank ``1 + rank_gap``
    (clamped to K - 1) measures how decisively the top location cluster beats competing locations
    without touching any gallery label or GPS coordinate.
    """
    s = np.asarray(s_v_topk, dtype=np.float64)
    if s.ndim != 2:
        raise ValueError("s_v_topk must be [Q, K]")
    if s.shape[1] < 2:
        return np.zeros(s.shape[0], dtype=np.float64)
    j = min(max(1, int(rank_gap)), s.shape[1] - 1)
    return s[:, 0] - s[:, j]


def margin_gate_weight(s_v_topk, margin_tau=None, rank_gap=6, soft_width=0.0):
    """Per-query tie-breaker gate weight g_q in [0, 1] ([Q]).

    * margin_tau is None / <= 0 / +inf -> 1.0 everywhere (gate always open = standard fusion).
    * When ViT margin m(q) > margin_tau (confident query): g_q = 0 -> alpha_eff = 1.0 (pure ViT).
    * When ViT margin m(q) <= margin_tau (ambiguous tie):  g_q = 1 -> Lebesgue tie-breaker active.
    """
    s = np.asarray(s_v_topk, dtype=np.float64)
    q = s.shape[0]
    if margin_tau is None:
        return np.ones(q, dtype=np.float64)
    tau = float(margin_tau)
    if tau <= 0.0 or not np.isfinite(tau):
        return np.ones(q, dtype=np.float64)
    m = vit_margin(s, rank_gap=rank_gap)
    if soft_width and float(soft_width) > 0.0:
        z = np.clip((m - tau) / float(soft_width), -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(z))
    return (m <= tau).astype(np.float64)


def fallback_report(q_fallback, rel_q, c, low=1e-3):
    """Rates reported with every hybrid run."""
    return dict(query_anchor_fallback_rate=float(np.mean(q_fallback)),
                query_geometry_off_rate=float(np.mean(np.asarray(rel_q) <= low)),
                pair_geometry_off_rate=float(np.mean(np.asarray(c) <= low)),
                mean_pair_confidence=float(np.mean(c)))
