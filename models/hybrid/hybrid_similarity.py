# -*- coding: utf-8 -*-
"""Late fusion / re-ranking of the ViT similarity with the Lebesgue geometry similarity (NumPy).

    s_H(q, g) = alpha * s_V(q, g) + (1 - alpha) * s_L(q, g)

    s_V = cos(z_V(q), z_V(g))                                (ViT embeddings, L2-normalised here)
    s_L = max_t cos(z_L(q), Roll_t z_L(g))                   (models/geometry)

alpha = 1 -> ViT only, alpha = 0 -> Lebesgue only.

Calibration.  The two cosines live on different scales (s_L of non-negative descriptors is
squeezed near 1, s_V is spread out), so mixing them raw makes alpha meaningless.  Label-free
options (they use the scores of the candidate list only, never a label):
    none          raw scores
    zscore_topk   per query, standardise each branch over its Top-K candidate list
    minmax_topk   per query, min-max each branch over its Top-K candidate list
    global        affine map with (mean, std) estimated on a VALIDATION split and stored in a file
Never fit a calibration or alpha on test labels.
"""
from __future__ import division, print_function

import numpy as np

CALIBRATIONS = ('none', 'zscore_topk', 'minmax_topk', 'global')


def l2_normalize(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def vit_similarity(query_f, gallery_f):
    """Cosine similarity matrix [Q, G] (float32).  The legacy features have norm sqrt((block+1)/block);
    they are re-normalised so that s_V is a true cosine."""
    return l2_normalize(query_f) @ l2_normalize(gallery_f).T


def topk_indices(sim, k):
    """Indices of the k largest entries per row, sorted by decreasing score (ties -> lower index)."""
    k = min(int(k), sim.shape[1])
    part = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(sim, part, axis=1), axis=1, kind='stable')
    return np.take_along_axis(part, order, axis=1)


def calibrate(scores, mode='zscore_topk', stats=None, eps=1e-6):
    """scores [Q, K] over each query's candidate list."""
    s = np.asarray(scores, dtype=np.float64)
    if mode == 'none':
        return s
    if mode == 'zscore_topk':
        mu = s.mean(axis=1, keepdims=True)
        sd = s.std(axis=1, keepdims=True)
        return np.where(sd > eps, (s - mu) / np.maximum(sd, eps), 0.0)
    if mode == 'minmax_topk':
        lo = s.min(axis=1, keepdims=True)
        hi = s.max(axis=1, keepdims=True)
        return np.where(hi - lo > eps, (s - lo) / np.maximum(hi - lo, eps), 0.5)
    if mode == 'global':
        if not stats:
            raise ValueError("calibration=global needs stats={'mean': .., 'std': ..} from a validation split")
        return (s - float(stats['mean'])) / max(float(stats['std']), eps)
    raise ValueError("calibration must be one of {}".format(CALIBRATIONS))


def hybrid_score(s_v, s_l, alpha):
    """alpha: scalar or array broadcastable to the scores."""
    a = np.asarray(alpha, dtype=np.float64)
    if np.any(a < 0) or np.any(a > 1):
        raise ValueError("alpha must be in [0, 1]")
    return a * s_v + (1.0 - a) * s_l


def rerank_topk(s_v_topk, s_l_topk, topk_idx, alpha=0.5, calibration='zscore_topk', stats_v=None,
                stats_l=None):
    """Re-order each query's Top-K list by the hybrid score.

    s_v_topk, s_l_topk, topk_idx : [Q, K]   (topk_idx sorted by decreasing ViT score)
    alpha : scalar | [Q] | [Q, K]
    returns (new_idx [Q, K], fused [Q, K] sorted)   -- ties keep the ViT order (stable sort).
    """
    v = calibrate(s_v_topk, calibration, stats_v)
    l = calibrate(s_l_topk, calibration, stats_l)
    a = np.asarray(alpha, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    fused = hybrid_score(v, l, a)
    order = np.argsort(-fused, axis=1, kind='stable')
    return np.take_along_axis(topk_idx, order, axis=1), np.take_along_axis(fused, order, axis=1)


def full_ranking_after_rerank(sim_v, new_topk_idx, max_rank=100):
    """Ranking list [Q, max_rank]: the re-ranked Top-K first, then the remaining gallery in ViT order."""
    Q, K = new_topk_idx.shape
    max_rank = min(max_rank, sim_v.shape[1])
    if max_rank <= K:
        return new_topk_idx[:, :max_rank]
    base = topk_indices(sim_v, max_rank + K)                 # enough to fill after removing the Top-K
    out = np.zeros((Q, max_rank), dtype=np.int64)
    for q in range(Q):
        rest = base[q][~np.isin(base[q], new_topk_idx[q])]
        out[q, :K] = new_topk_idx[q]
        out[q, K:] = rest[:max_rank - K]
    return out


def topk_coverage(topk_idx, query_labels, gallery_labels):
    """Share of queries whose Top-K contains at least one correct gallery image = upper bound of
    Recall@1 for ANY re-ranking of that list."""
    hit = (gallery_labels[topk_idx] == np.asarray(query_labels)[:, None]).any(axis=1)
    return float(hit.mean())
