# -*- coding: utf-8 -*-
"""Unit tests for Hybrid ViT + Lebesgue fusion, quality gating, and degradations (Sections 8, 14, 15)."""
from __future__ import division, print_function

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.hybrid.hybrid_similarity import (  # noqa: E402
    vit_similarity, topk_indices, calibrate, hybrid_score,
    rerank_topk, full_ranking_after_rerank, topk_coverage
)
from models.hybrid.confidence_fusion import (  # noqa: E402
    pair_confidence, effective_alpha, fallback_report, vit_margin, margin_gate_weight
)
from models.geometry.quality import (  # noqa: E402
    laplacian_variance, mask_signals, geometry_reliability, degrade_image, degrade_mask
)
from models.geometry.pipeline import GeometryFeatures  # noqa: E402
from models.geometry.geometric_matching import GeometryMatcher  # noqa: E402
from models.geometry.building_segmentation import BuildingSegmenter, SEGFORMER_LOVEDA_DEFAULT_ID  # noqa: E402


class TestHybridAndQualityGate(unittest.TestCase):

    def test_alpha_extremes_and_topk_reranking(self):
        Q, G, K = 4, 10, 5
        rng = np.random.default_rng(0)
        qf = rng.standard_normal((Q, 32)).astype(np.float32)
        gf = rng.standard_normal((G, 32)).astype(np.float32)
        sim_v = vit_similarity(qf, gf)
        tk = topk_indices(sim_v, K)
        s_v_tk = np.take_along_axis(sim_v, tk, axis=1)
        s_l_tk = rng.uniform(0.0, 1.0, size=(Q, K))

        # alpha = 1.0 must preserve the exact ViT Top-K ordering
        idx_1, _ = rerank_topk(s_v_tk, s_l_tk, tk, alpha=1.0, calibration='zscore_topk')
        self.assertTrue(np.array_equal(idx_1, tk))

        # alpha = 0.0 must sort each query's Top-K by s_L
        idx_0, _ = rerank_topk(s_v_tk, s_l_tk, tk, alpha=0.0, calibration='none')
        for q in range(Q):
            best_local = int(np.argmax(s_l_tk[q]))
            self.assertEqual(int(idx_0[q, 0]), int(tk[q, best_local]))

        full_rank = full_ranking_after_rerank(sim_v, idx_0, max_rank=8)
        self.assertEqual(full_rank.shape, (Q, 8))
        for q in range(Q):
            self.assertEqual(len(set(full_rank[q].tolist())), 8)

    def test_calibration_modes_and_topk_coverage(self):
        scores = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0]])
        z = calibrate(scores, 'zscore_topk')
        self.assertAlmostEqual(float(z[0].mean()), 0.0, places=6)
        self.assertAlmostEqual(float(z[0].std()), 1.0, places=6)
        # Constant row produces 0 without NaN
        self.assertTrue(np.all(z[1] == 0.0))

        mm = calibrate(scores, 'minmax_topk')
        self.assertAlmostEqual(float(mm[0].min()), 0.0, places=6)
        self.assertAlmostEqual(float(mm[0].max()), 1.0, places=6)
        self.assertTrue(np.all(mm[1] == 0.5))

        tk = np.array([[0, 1, 2], [3, 4, 5]])
        qlab = np.array([10, 20])
        glab = np.array([99, 10, 99, 99, 99, 99])
        self.assertAlmostEqual(topk_coverage(tk, qlab, glab), 0.5)

    def test_adaptive_alpha_falls_back_to_vit_when_geometry_unreliable(self):
        # Query 0 has sharp image & good building support -> reliability near 1 -> alpha_eff ~ alpha
        sig_good = dict(lap_var=120.0, seg_confidence=0.90, building_ratio=0.25,
                        invalid_ratio=0.0, n_polygons=3, anchor_fallback=False, validated=True)
        # Query 1 has no polygons / empty building mask -> reliability == 0 -> alpha_eff == 1.0 (pure ViT)
        sig_empty = dict(lap_var=120.0, seg_confidence=0.90, building_ratio=0.0,
                         invalid_ratio=0.0, n_polygons=0, anchor_fallback=True, validated=True)
        # Query 2 is severely blurred -> reliability == 0 -> alpha_eff == 1.0
        sig_blur = dict(lap_var=5.0, seg_confidence=0.40, building_ratio=0.20,
                        invalid_ratio=0.0, n_polygons=2, anchor_fallback=False, validated=True)

        r_good = geometry_reliability(sig_good)
        r_empty = geometry_reliability(sig_empty)
        r_blur = geometry_reliability(sig_blur)
        self.assertGreater(r_good, 0.95)
        self.assertEqual(r_empty, 0.0)
        self.assertEqual(r_blur, 0.0)

        rel_q = np.array([r_good, r_empty, r_blur])
        rel_g = np.ones((3, 4))
        c = pair_confidence(rel_q, rel_g, combine='product')
        a_eff = effective_alpha(0.6, c)
        self.assertLess(float(a_eff[0, 0]), 0.65)
        self.assertAlmostEqual(float(a_eff[1, 0]), 1.0, places=9)
        self.assertAlmostEqual(float(a_eff[2, 0]), 1.0, places=9)

        fb = fallback_report([False, True, False], rel_q, c)
        self.assertAlmostEqual(fb['query_anchor_fallback_rate'], 1.0 / 3.0)
        self.assertAlmostEqual(fb['query_geometry_off_rate'], 2.0 / 3.0)

    def test_image_and_mask_degradations_for_robustness_checks(self):
        rng = np.random.default_rng(3)
        img = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
        sharp_lap = laplacian_variance(img)
        blurred = degrade_image(img, 'gaussian_blur', 4.0)
        mot = degrade_image(img, 'motion_blur', 9)
        bright = degrade_image(img, 'brightness', 0.5)
        noisy = degrade_image(img, 'noise', 15.0, rng=rng)
        self.assertLess(laplacian_variance(blurred), sharp_lap)
        self.assertLess(laplacian_variance(mot), sharp_lap)
        self.assertEqual(bright.shape, img.shape)
        self.assertEqual(noisy.shape, img.shape)

        prob = np.zeros((128, 128), dtype=np.float32)
        prob[30:90, 40:100] = 0.95
        for kind, strength in [('flip', 0.1), ('erode', 2), ('dilate', 2), ('drop', 0.5)]:
            deg = degrade_mask(prob, kind, strength, rng=rng)
            self.assertEqual(deg.shape, prob.shape)
            sig = mask_signals(deg, deg >= 0.5)
            self.assertGreaterEqual(sig['entropy'], 0.0)

    def test_margin_gate_tie_breaker_preserves_confident_vit_and_reranks_ambiguous(self):
        # Simulate DenseUAV Top-10 where each location has 6 zoom crops:
        # Query 0: confident ViT hit (ranks 0..5 = ~0.92..0.90, rank 6 = 0.72 -> margin_6 = 0.20 > tau=0.08)
        # Query 1: hesitant ViT (rank 0 wrong cls = 0.81, rank 1 true cls = 0.80, rank 6 = 0.76 -> margin_6 = 0.05 <= 0.08)
        s_v = np.array([
            [0.92, 0.915, 0.91, 0.905, 0.90, 0.895, 0.72, 0.71, 0.70, 0.69],
            [0.81, 0.805, 0.79, 0.785, 0.78, 0.775, 0.76, 0.75, 0.74, 0.73],
        ], dtype=np.float64)
        # Suppose Lebesgue strongly favors candidate 2 on Query 0 (noise!) and candidate 1 on Query 1 (true fix!)
        s_l = np.array([
            [0.20, 0.30, 0.99, 0.25, 0.20, 0.20, 0.10, 0.10, 0.10, 0.10],
            [0.30, 0.98, 0.25, 0.20, 0.20, 0.20, 0.10, 0.10, 0.10, 0.10],
        ], dtype=np.float64)
        tk = np.tile(np.arange(10, dtype=np.int64), (2, 1))

        m = vit_margin(s_v, rank_gap=6)
        self.assertAlmostEqual(float(m[0]), 0.20, places=6)
        self.assertAlmostEqual(float(m[1]), 0.05, places=6)

        mg = margin_gate_weight(s_v, margin_tau=0.08, rank_gap=6, soft_width=0.0)
        self.assertEqual(float(mg[0]), 0.0)   # confident -> gate closed -> pure ViT!
        self.assertEqual(float(mg[1]), 1.0)   # hesitant  -> gate open   -> Lebesgue tie-breaker!

        a_eff = effective_alpha(0.75, mg[:, None] * np.ones_like(s_v))
        new_tk, _ = rerank_topk(s_v, s_l, tk, alpha=a_eff, calibration='zscore_topk')
        # Query 0 keeps exact ViT Top-K despite noisy s_l[0, 2]=0.99
        self.assertTrue(np.array_equal(new_tk[0], tk[0]))
        # Query 1 promotes candidate 1 to Top-1 via Lebesgue tie-breaking
        self.assertEqual(int(new_tk[1, 0]), 1)

    def test_multiscale_geometry_matcher_and_oof_margin_tuning(self):
        from scripts.evaluate_hybrid import tune_margin_alpha_out_of_fold, DEFAULT_HYBRID
        from models.geometry.quality import DEFAULTS as QUALITY_DEFAULTS
        from models.geometry.lebesgue_core import cell_areas

        # Build synthetic GeometryFeatures with fine_rings=12, fine_sectors=16, A=2 anchors, S=3 scales [0.8, 1.0, 1.2]
        rng = np.random.default_rng(42)
        nq, ng, A, fr, ft = 6, 12, 2, 12, 16
        q_hist = np.zeros((nq, A, 1, 3, fr, ft), dtype=np.float32)
        g_hist = rng.uniform(0.0, 0.02, size=(ng, A, 3, 3, fr, ft)).astype(np.float32)
        for qi in range(nq):
            # Give each location qi a distinct radial+angular layout so different locations do not alias under rotation
            pat = np.zeros((3, fr, ft), dtype=np.float32)
            r0 = (2 * qi) % (fr - 2)
            s_gap = 2 * (1 + (qi % 3))
            pat[:, r0:r0 + 2, 0:2] = 0.90
            pat[:, (r0 + 5) % (fr - 2):(r0 + 7) % (fr - 2) or 2, s_gap:s_gap + 2] = 0.65
            q_hist[qi, 1, 0] = pat
            # True gallery match is at gi = 2 * qi, ONLY at scale index 0 (scale=0.8) and shifted by +4 fine sectors!
            g_hist[2 * qi, 1, 0] = np.roll(pat, shift=4, axis=-1)
            # At scale=1.0 (index 1), true gallery has a mismatched ring pattern
            g_hist[2 * qi, 1, 1] = np.roll(pat[:, ::-1, :], shift=2, axis=-1)

        ca = cell_areas(fr, ft, 1.0, 1.0)

        def _make_gf(n, hist, scales, prefix):
            used = np.zeros((n, A), dtype=bool)
            used[:, 1] = True
            S = len(scales)
            return GeometryFeatures(
                keys=['{}/{:04d}.jpg'.format(prefix, i) for i in range(n)],
                hist=hist,
                valid_area=np.broadcast_to(ca, (n, A, S, fr, ft)).copy().astype(np.float32),
                cell_area_fine=ca,
                anchor_xy=np.full((n, A, 2), 128.0, dtype=np.float32),
                anchor_offset=np.zeros((n, A, 2), dtype=np.float32),
                anchor_conf=np.ones((n, A), dtype=np.float32),
                anchor_used=used,
                fallback=np.zeros(n, dtype=bool),
                reliability=np.ones(n, dtype=np.float32),
                building_ratio=np.full(n, 0.25, dtype=np.float32),
                lap_var=np.full(n, 120.0, dtype=np.float32),
                seg_conf=np.full(n, 0.90, dtype=np.float32),
                n_polygons=np.full(n, 2, dtype=np.int32),
                n_vertices=np.full(n, 8, dtype=np.int32),
                meta=dict(fine_rings=fr, fine_sectors=ft, scales=scales, beta=1.0,
                          weight_function='linear', normalization='raw', validated=True),
            )

        qf = _make_gf(nq, q_hist, [1.0], 'q')
        gf = _make_gf(ng, g_hist, [0.8, 1.0, 1.2], 'g')

        m_single = GeometryMatcher(qf, gf, num_rings=3, num_sectors=8, scale_search=False)
        m_multi = GeometryMatcher(qf, gf, num_rings=3, num_sectors=8, scale_search=True)

        s1, _, _ = m_single.similarity(0, [0])
        sm, _, _ = m_multi.similarity(0, [0])
        self.assertGreater(float(sm[0]), 0.99)
        self.assertGreater(float(sm[0]), float(s1[0]) + 0.25)

        mat_multi = m_multi.similarity_matrix(np.arange(nq), np.arange(ng))
        self.assertAlmostEqual(float(mat_multi[0, 0]), float(sm[0]), places=5)

        # Test OOF margin-alpha tuning when ViT has narrow margin (0.81 - 0.76 = 0.05 <= tau) on the queries
        sim_v = np.full((nq, ng), 0.76, dtype=np.float32)
        q_labels = np.arange(nq, dtype=np.int64)
        g_labels = np.repeat(np.arange(nq, dtype=np.int64), 2)
        for qi in range(nq):
            wrong_gi = (2 * qi + 2) % ng
            sim_v[qi, wrong_gi] = 0.81   # slight ViT false positive
            sim_v[qi, 2 * qi] = 0.80     # true gallery close behind -> narrow margin = 0.05!
        tk = topk_indices(sim_v, 5)
        s_l_tk = np.zeros((nq, 5), dtype=np.float64)
        for qi in range(nq):
            s_l_tk[qi], _, _ = m_multi.similarity(qi, tk[qi])
        q_ll = np.column_stack([30.0 + 0.001 * q_labels, 120.0 + 0.001 * q_labels])
        g_ll = np.column_stack([30.0 + 0.001 * g_labels, 120.0 + 0.001 * g_labels])
        g_cfg = dict(num_rings=3, num_sectors=8, weight_function='linear', normalization='raw',
                     anchor_mode='nearest_vertex', rotation_mode='circular_shift', rotation_search=True,
                     scale_search=True)
        h_cfg = dict(DEFAULT_HYBRID, adaptive_alpha=True, margin_gate=True, margin_rank_gap=2)
        out, _, _ = tune_margin_alpha_out_of_fold(
            sim_v, tk, s_l_tk, q_labels, g_labels, q_ll, g_ll, qf, gf, g_cfg, h_cfg, QUALITY_DEFAULTS)
        self.assertGreater(out['recall@1'], 0.8)
        self.assertTrue(out['margin_gate'])
        self.assertTrue(out['scale_search'])

    def test_segformer_loveda_default_and_building_index_resolution(self):
        import types
        import unittest.mock as mock
        import torch
        import transformers

        self.assertEqual(SEGFORMER_LOVEDA_DEFAULT_ID, 'wu-pr-gw/segformer-b2-finetuned-with-LoveDA')

        class _DummySegformer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 8, kernel_size=1)
                self.config = types.SimpleNamespace(
                    id2label={0: 'Ignore', 1: 'Background', 2: 'Building', 3: 'Road'},
                    _commit_hash='abc123',
                )

            def forward(self, pixel_values):
                return types.SimpleNamespace(logits=self.conv(pixel_values))

        with mock.patch.object(transformers.SegformerForSemanticSegmentation, 'from_pretrained',
                               return_value=_DummySegformer()):
            seg = BuildingSegmenter(backend='hf_segformer', input_size=128, validated=True)
            self.assertEqual(seg.backend, 'hf_segformer')
            self.assertEqual(seg.building_index, 2)
            self.assertTrue(seg.validated)
            out = seg(torch.rand(2, 3, 70, 90))
            self.assertEqual(tuple(out['building_probability'].shape), (2, 1, 70, 90))
            self.assertEqual(tuple(out['building_binary_mask'].shape), (2, 1, 70, 90))
            self.assertEqual(tuple(out['confidence'].shape), (2,))


if __name__ == '__main__':
    unittest.main(verbosity=2)

