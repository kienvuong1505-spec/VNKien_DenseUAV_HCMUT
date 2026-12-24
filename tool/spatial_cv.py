# -*- coding: utf-8 -*-
"""Campus-level cross-validation folds for DenseUAV (NumPy / SciPy, CPU).

DenseUAV samples one location every ~20 m.  Splitting the 777 test locations at random by ID puts
a direct grid neighbour of most locations on the other side of the split, so a hyper-parameter
"tuned out of fold" has in fact seen almost the same ground.  The four test campuses are separated
by hundreds of metres; cutting between campuses removes that leakage.

    campus_clusters   single-linkage clusters of the GPS positions (link_m = 100 m)
    campus_pair_folds the three ways to cut 4 campuses into 2 + 2
    campus_loo_folds  leave-one-campus-out
    location_folds    the former random split by location ID (kept as a reference only)

GPS is used here ONLY to decide which queries may share hyper-parameters.  It never enters a
similarity score.  A "fold" is the boolean mask of the queries that are SCORED; the parameters
applied to them are selected on the complement of that mask.
"""
from __future__ import division, print_function

from collections import OrderedDict

import numpy as np

from tool.retrieval_metrics import haversine_m

CAMPUS_LINK_M = 100.0


def _pairwise_m(lonlat):
    p = np.asarray(lonlat, dtype=np.float64)
    return haversine_m(p[:, None, 0], p[:, None, 1], p[None, :, 0], p[None, :, 1])


def campus_clusters(lonlat, link_m=CAMPUS_LINK_M):
    """lonlat [n, 2] (degrees) -> cluster id [n], numbered 0.. in order of first appearance.

    Two positions belong to the same campus when a chain of steps <= ``link_m`` metres joins them.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    p = np.asarray(lonlat, dtype=np.float64)
    uniq, inv = np.unique(p, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    _, lab = connected_components(csr_matrix(_pairwise_m(uniq) <= float(link_m)), directed=False)
    lab = lab[inv]
    order = OrderedDict((int(c), None) for c in lab)
    remap = {c: i for i, c in enumerate(order)}
    return np.array([remap[int(c)] for c in lab], dtype=np.int64)


def campus_pair_folds(groups):
    """The three 2 + 2 cuts of four campuses -> OrderedDict(name -> [mask, mask])."""
    g = np.asarray(groups)
    ids = np.unique(g)
    if len(ids) != 4:
        raise ValueError("2+2 campus folds need exactly 4 campuses, got {}".format(len(ids)))
    a, b, c, d = ids.tolist()
    out = OrderedDict()
    for left, right in (((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))):
        name = '{}|{}'.format('+'.join('T%d' % (x + 1) for x in left), '+'.join('T%d' % (x + 1) for x in right))
        out[name] = [np.isin(g, left), np.isin(g, right)]
    return out


def campus_loo_folds(groups):
    """Leave-one-campus-out: one scored mask per campus."""
    g = np.asarray(groups)
    return [g == i for i in np.unique(g)]


def location_folds(labels, seed=666):
    """Former protocol: random halves of the location IDs (NOT spatially disjoint)."""
    labels = np.asarray(labels)
    classes = np.unique(labels)
    perm = np.random.default_rng(seed).permutation(classes)
    half = max(1, len(perm) // 2)
    mask_a = np.isin(labels, perm[:half])
    return [mask_a, ~mask_a] if (~mask_a).any() else [mask_a, mask_a.copy()]


def check_folds(folds, n):
    """Folds must be a partition of the queries (or the degenerate single-location case)."""
    m = [np.asarray(f, dtype=bool).reshape(-1) for f in folds]
    if len(m) < 2 or any(len(f) != n for f in m):
        raise ValueError("need at least two boolean masks of length {}".format(n))
    cover = np.sum(m, axis=0)
    if not (np.all(cover == 1) or all(f.all() for f in m)):
        raise ValueError("folds must cover every query exactly once")
    return m


def leakage_rate(lonlat, folds, radius_m=21.0):
    """Share of distinct locations with another location of a different fold closer than radius_m."""
    p = np.asarray(lonlat, dtype=np.float64)
    fold_id = np.argmax(np.stack(check_folds(folds, len(p)), axis=0), axis=0)
    uniq, first = np.unique(p, axis=0, return_index=True)
    d = _pairwise_m(uniq)
    f = fold_id[first]
    return float(np.mean(((d <= float(radius_m)) & (f[:, None] != f[None, :])).any(axis=1)))
