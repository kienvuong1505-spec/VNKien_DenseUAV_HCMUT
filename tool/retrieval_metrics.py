# -*- coding: utf-8 -*-
"""Retrieval / localisation metrics for DenseUAV (NumPy, CPU).

Definitions are the ones of the original scripts (evaluate_gpu.py, evaluateDistance.py):

* Recall@K : a query is correct if one of its first K gallery images has the query's label
             (CMC[K-1] of evaluate_gpu.py).
* SDM@K    : SUM_{i=1..K} (K - i + 1) exp(-s d_i) / SUM_{i=1..K} (K - i + 1),  s = 5e3,
             d_i = Euclidean distance between (longitude, latitude) of the query and of the i-th
             retrieved image, IN DEGREES (paper Eq. 3-4, evaluateDistance.evaluateSingle).
             ``legacy_float32=True`` reproduces the float32 cast of the original script bit for bit.
* MA@m     : share of queries whose Top-1 is closer than m METRES (Haversine, R = 6378.137 km, as in
             evaluateDistance.latlog2meter).  Note: it is a Top-1 metre accuracy, not a Top-K.
* error    : Haversine distance (m) between the query position and its Top-1 gallery position.

GPS is used ONLY here, to score a ranking that was produced without it.
"""
from __future__ import division, print_function

import math
import os

import numpy as np

EARTH_RADIUS_M = 6378137.0


# --------------------------------------------------------------------------------------
# io helpers
# --------------------------------------------------------------------------------------
def path_key(path, depth=3):
    """'D:/.../test\\query_drone\\002256\\H80.JPG ' -> 'query_drone/002256/H80.JPG'."""
    if isinstance(path, np.ndarray) and path.size == 1:
        path = path.item()
    s = str(path).strip(" \t\r\n[]'\"")
    parts = [p for p in s.replace('\\', '/').split('/') if p]
    return '/'.join(parts[-depth:])


def load_vit_features(path):
    """pytorch_result_1.mat (original format) or .npz with the same fields.
    -> dict(query_f, query_label, query_key, gallery_f, gallery_label, gallery_key)"""
    if path.lower().endswith('.npz'):
        z = np.load(path, allow_pickle=False)
        d = {k: z[k] for k in z.files}
    else:
        import scipy.io
        d = scipy.io.loadmat(path)
    out = {}
    for side in ('query', 'gallery'):
        out[side + '_f'] = np.asarray(d[side + '_f'], dtype=np.float32)
        out[side + '_label'] = np.asarray(d[side + '_label']).reshape(-1).astype(np.int64)
        out[side + '_key'] = [path_key(p) for p in np.asarray(d[side + '_path']).reshape(-1)]
        if not (len(out[side + '_f']) == len(out[side + '_label']) == len(out[side + '_key'])):
            raise ValueError("inconsistent {} arrays in {}".format(side, path))
    return out


def parse_gps_file(path):
    """Dense_GPS_ALL.txt: '<split>/<view>/<class>/<file> E<lon> N<lat> <height>' -> {class: (lon, lat)}."""
    pos = {}
    with open(path, 'r', encoding='utf-8') as f:
        for ln, line in enumerate(f, 1):
            t = line.split()
            if not t:
                continue
            if len(t) < 3:
                raise ValueError("bad GPS line {}: {}".format(ln, line.strip()))
            cls = t[0].replace('\\', '/').split('/')[-2]
            lon = lat = None
            for tok in t[1:3]:
                u = tok.upper()
                if u.startswith('E') or u.startswith('W'):
                    lon = float(u[1:]) * (-1.0 if u.startswith('W') else 1.0)
                elif u.startswith('N') or u.startswith('S'):
                    lat = float(u[1:]) * (-1.0 if u.startswith('S') else 1.0)
            if lon is None or lat is None:
                raise ValueError("bad GPS line {} (need E<lon> N<lat>): {}".format(ln, line.strip()))
            pos[cls] = (lon, lat)
    return pos


def positions_for_labels(labels, gps, width=6):
    """labels [n] int -> lonlat [n, 2] float64 (class folder = zero-padded label)."""
    out = np.zeros((len(labels), 2), dtype=np.float64)
    for i, l in enumerate(labels):
        key = str(int(l)).zfill(width)
        if key not in gps:
            raise KeyError("class {} has no GPS entry".format(key))
        out[i] = gps[key]
    return out


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------
def haversine_m(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = [np.radians(np.asarray(x, dtype=np.float64)) for x in (lon1, lat1, lon2, lat2)]
    a = np.sin((lat1 - lat2) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon1 - lon2) / 2) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def recall_at_k(rank_idx, q_labels, g_labels, ks=(1, 5, 10)):
    """rank_idx [Q, R] gallery indices by decreasing score."""
    hits = g_labels[rank_idx] == np.asarray(q_labels)[:, None]
    out = {}
    for k in ks:
        if k > rank_idx.shape[1]:
            raise ValueError("Recall@{} needs a ranking of at least {} entries".format(k, k))
        out[int(k)] = float(hits[:, :k].any(axis=1).mean())
    return out


def first_hit_rank(rank_idx, q_labels, g_labels):
    """0-based rank of the first correct gallery image, -1 if absent from the list."""
    hits = g_labels[rank_idx] == np.asarray(q_labels)[:, None]
    r = hits.argmax(axis=1)
    return np.where(hits.any(axis=1), r, -1)


def sdm_at_k(rank_idx, q_lonlat, g_lonlat, ks=(1, 5), s=5e3, legacy_float32=True):
    out = {}
    dt = np.float32 if legacy_float32 else np.float64
    q = np.asarray(q_lonlat, dtype=dt)
    g = np.asarray(g_lonlat, dtype=dt)
    for k in ks:
        idx = rank_idx[:, :k]
        diff = g[idx] - q[:, None, :]                                  # [Q, k, 2]
        d = np.sqrt((diff * diff).sum(axis=2).astype(dt))
        weight = np.ones(k) - np.arange(k) / float(k)
        with np.errstate(over='ignore'):
            m = 1.0 / np.exp(d.astype(np.float64) * s if not legacy_float32 else d * dt(s))
        out[int(k)] = float(((m * weight).sum(axis=1) / weight.sum()).mean())
    return out


def top1_error_m(rank_idx, q_lonlat, g_lonlat):
    g1 = np.asarray(g_lonlat)[rank_idx[:, 0]]
    q = np.asarray(q_lonlat)
    return haversine_m(q[:, 0], q[:, 1], g1[:, 0], g1[:, 1])


def meter_accuracy(err_m, thresholds=(5, 10, 20)):
    return {int(t): float((err_m < t).mean()) for t in thresholds}


def average_precision_legacy(sim, q_labels, g_labels):
    """Mean AP exactly as evaluate_gpu.compute_mAP (trapezoidal), from the full similarity matrix."""
    aps = []
    for q in range(sim.shape[0]):
        order = np.argsort(sim[q])[::-1]
        good = np.flatnonzero(g_labels[order] == q_labels[q])
        if len(good) == 0:
            continue
        ap = 0.0
        ngood = len(good)
        for i, r in enumerate(good):
            precision = (i + 1) / float(r + 1)
            old = i / float(r) if r != 0 else 1.0
            ap += (old + precision) / 2.0 / ngood
        aps.append(ap)
    return float(np.sum(aps) / sim.shape[0])


def evaluate_ranking(rank_idx, q_labels, g_labels, q_lonlat, g_lonlat, recall_ks=(1, 5, 10), sdm_ks=(1, 5),
                     ma_thresholds=(5, 10, 20), legacy_float32=True):
    """All required metrics for one ranking.  Percentages are returned as fractions in [0, 1]."""
    err = top1_error_m(rank_idx, q_lonlat, g_lonlat)
    res = dict(n_query=int(rank_idx.shape[0]))
    for k, v in recall_at_k(rank_idx, q_labels, g_labels, recall_ks).items():
        res['recall@%d' % k] = v
    for k, v in sdm_at_k(rank_idx, q_lonlat, g_lonlat, sdm_ks, legacy_float32=legacy_float32).items():
        res['sdm@%d' % k] = v
    for t, v in meter_accuracy(err, ma_thresholds).items():
        res['ma@%dm' % t] = v
    res['mean_error_m'] = float(err.mean())
    res['median_error_m'] = float(np.median(err))
    res['top1_correct'] = (g_labels[rank_idx[:, 0]] == np.asarray(q_labels))
    res['top1_error_m'] = err
    return res


def mcnemar(correct_a, correct_b):
    """Exact two-sided McNemar test on paired Top-1 correctness (same queries)."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n01 = int((~a & b).sum())      # a wrong, b right
    n10 = int((a & ~b).sum())      # a right, b wrong
    n = n01 + n10
    if n == 0:
        return dict(b_only=n01, a_only=n10, p_value=1.0)
    k = min(n01, n10)
    p = (2 * sum(math.comb(n, i) for i in range(0, k + 1))) / (1 << n)
    return dict(b_only=n01, a_only=n10, p_value=float(min(1.0, p)))


def scalar_metrics(res):
    return {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}


def fmt_pct(x):
    return '%.2f' % (100.0 * x)



