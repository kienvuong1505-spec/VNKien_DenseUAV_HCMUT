# -*- coding: utf-8 -*-
"""Campus-level folds: no campus on both sides, and parameters never see the queries they score."""
import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tool.spatial_cv import (campus_clusters, campus_pair_folds, campus_loo_folds,  # noqa: E402
                             location_folds, leakage_rate, check_folds)

M_PER_DEG = 111320.0


def _four_campuses(side=6, step_m=20.0, gap_m=600.0, repeat=3):
    """Four side x side grids (20 m steps) far apart; every location is queried ``repeat`` times."""
    lat0, pts, camp = 30.0, [], []
    for c in range(4):
        for i in range(side):
            for j in range(side):
                x = c * (side * step_m + gap_m) + i * step_m
                pts.append((120.0 + x / (M_PER_DEG * np.cos(np.radians(lat0))), lat0 + j * step_m / M_PER_DEG))
                camp.append(c)
    n = len(pts)
    return np.repeat(np.array(pts), repeat, axis=0), np.repeat(camp, repeat), np.repeat(np.arange(n), repeat)


class SpatialFoldsTest(unittest.TestCase):
    def setUp(self):
        self.ll, self.campus, self.label = _four_campuses()

    def test_clusters_recover_campuses_for_a_wide_range_of_thresholds(self):
        for link in (25.0, 50.0, 100.0, 300.0):
            np.testing.assert_array_equal(campus_clusters(self.ll, link), self.campus)

    def test_no_campus_is_on_both_sides(self):
        groups = campus_clusters(self.ll)
        cuts = campus_pair_folds(groups)
        self.assertEqual(len(cuts), 3)
        for folds in list(cuts.values()) + [campus_loo_folds(groups)]:
            check_folds(folds, len(groups))
            for f in folds:
                self.assertEqual(set(groups[f]) & set(groups[~f]), set())
            self.assertEqual(leakage_rate(self.ll, folds), 0.0)
        self.assertEqual([len(set(groups[f])) for f in cuts['T1+T2|T3+T4']], [2, 2])

    def test_random_location_split_leaks_grid_neighbours(self):
        folds = location_folds(self.label, seed=666)
        for f in folds:                                  # one location never straddles the split ...
            self.assertEqual(set(self.label[f]) & set(self.label[~f]), set())
        self.assertGreater(leakage_rate(self.ll, folds), 0.5)       # ... but its neighbours do

    def test_folds_must_partition_the_queries(self):
        bad = np.zeros(len(self.label), dtype=bool)
        with self.assertRaises(ValueError):
            check_folds([bad, bad], len(bad))

    def test_parameters_are_selected_on_the_other_campuses_only(self):
        """Alpha applied to a campus pair must not change when the labels of that pair change."""
        from scripts.evaluate_hybrid import tune_alpha_out_of_fold, DEFAULT_HYBRID
        from models.geometry.quality import DEFAULTS as Q_DEFAULTS
        rng = np.random.default_rng(0)
        nq, ng = len(self.label), 144
        g_labels = np.arange(ng)
        g_ll = self.ll[::3]
        sim = rng.random((nq, ng)).astype(np.float32)
        topk = np.argsort(-sim, axis=1)[:, :20]
        s_l = rng.random((nq, 20))
        feats = [types.SimpleNamespace(reliability=np.ones(n), n_polygons=np.ones(n), building_ratio=np.ones(n),
                                       fallback=np.zeros(n), meta=dict(validated=True)) for n in (nq, ng)]
        g_cfg = dict(num_rings=3, num_sectors=8, weight_function='linear', normalization='raw',
                     anchor_mode='nearest_vertex', rotation_mode='circular_shift', rotation_search=True)
        h_cfg = dict(DEFAULT_HYBRID, adaptive_alpha=True)
        folds = campus_pair_folds(campus_clusters(self.ll))['T1+T2|T3+T4']

        def alpha_applied(q_labels):
            out, _, _ = tune_alpha_out_of_fold(sim, topk, s_l, q_labels, g_labels, self.ll, g_ll, feats[0], feats[1],
                                               g_cfg, h_cfg, Q_DEFAULTS, alphas=(0.0, 0.25, 0.5, 0.75, 1.0), folds=folds)
            return [f['alpha'] for f in out['folds']]

        # Labels that make alpha = 0 (geometry only) perfect on the pair being scored
        geo_best = topk[np.arange(nq), s_l.argmax(axis=1)]
        base = alpha_applied(self.label)
        peek = np.where(folds[0], g_labels[geo_best], self.label)
        changed = alpha_applied(peek)
        self.assertEqual(changed[0], base[0])            # scored pair: its own labels are never used
        self.assertEqual(changed[1], 0.0)                # the other pair does learn from them


if __name__ == '__main__':
    unittest.main()
