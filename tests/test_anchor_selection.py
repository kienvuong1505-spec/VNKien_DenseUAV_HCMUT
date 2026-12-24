# -*- coding: utf-8 -*-
"""Unit tests for polygon extraction and anchor selection x* (Section 6)."""
from __future__ import division, print_function

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.geometry.polygon_extraction import (  # noqa: E402
    BuildingPolygon, extract_polygons, clean_binary_mask, polygons_to_mask,
    regularize_building_polygon, _corner_stats
)
from models.geometry.anchor_selection import select_anchors, normalized_offsets, vertex_candidates  # noqa: E402
from models.geometry.pipeline import analyse_mask  # noqa: E402


class TestAnchorSelection(unittest.TestCase):

    def test_nearest_vertex_picks_closest_building_corner_to_image_center(self):
        H, W = 256, 256
        mask = np.zeros((H, W), dtype=np.uint8)
        # Rectangle with corner (140.5, 135.5) closest to centre (128.0, 128.0)
        mask[135:200, 140:210] = 1
        polys = extract_polygons(mask, clean=False, epsilon_frac=0.01)
        self.assertEqual(len(polys), 1)
        res = select_anchors(polys, (H, W), mode='nearest_vertex')
        self.assertFalse(res.fallback)
        self.assertTrue(bool(res.valid[0]))
        self.assertGreater(res.confidence[0], 0.5)
        dist = np.linalg.norm(res.xy[0] - np.array([140.5, 135.5]))
        self.assertLess(dist, 3.0)

    def test_image_center_mode_always_returns_center_without_fallback(self):
        H, W = 256, 256
        res = select_anchors([], (H, W), mode='image_center')
        self.assertFalse(res.fallback)
        self.assertTrue(bool(res.valid[0]))
        self.assertTrue(np.allclose(res.xy[0], [128.0, 128.0]))

    def test_empty_or_noisy_mask_falls_back_gracefully_without_crash(self):
        H, W = 256, 256
        empty = np.zeros((H, W), dtype=np.uint8)
        polys = extract_polygons(empty)
        self.assertEqual(len(polys), 0)
        res = select_anchors(polys, (H, W), mode='nearest_vertex')
        self.assertTrue(res.fallback)
        self.assertFalse(bool(res.valid[0]))
        self.assertTrue(np.allclose(res.xy[0], [128.0, 128.0]))

        # Tiny speckle noise is filtered out by clean_binary_mask
        noisy = np.zeros((H, W), dtype=np.uint8)
        noisy[50:52, 60:62] = 1
        noisy[180:182, 190:192] = 1
        cleaned = clean_binary_mask(noisy, min_component_frac=0.002)
        self.assertEqual(int(cleaned.sum()), 0)
        info = analyse_mask(noisy)
        self.assertTrue(info['fallback'])
        self.assertTrue(info['anchor_used'][0])
        self.assertFalse(info['anchor_used'][1:].any())

    def test_border_vertices_are_excluded_in_reliable_mode(self):
        H, W = 256, 256
        mask = np.zeros((H, W), dtype=np.uint8)
        # Building touching top-left border; interior corner (120, 120) is inside the frame
        mask[0:120, 0:120] = 1
        polys = extract_polygons(mask, clean=False, border_margin=3.0)
        res = select_anchors(polys, (H, W), mode='nearest_vertex', vertex_filter='reliable')
        self.assertFalse(res.fallback)
        # Only the interior corner ~(120, 120) should be selected, not border corners
        self.assertLess(np.linalg.norm(res.xy[0] - np.array([120.0, 120.0])), 4.0)

    def test_multi_anchor_selects_top_m_separated_vertices(self):
        H, W = 256, 256
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[60:115, 70:120] = 1
        mask[135:195, 140:205] = 1
        polys = extract_polygons(mask, clean=False)
        res = select_anchors(polys, (H, W), mode='multi_anchor', num_anchors=3, min_anchor_sep=0.08)
        self.assertFalse(res.fallback)
        self.assertEqual(len(res.xy), 3)
        self.assertTrue(np.all(res.valid))
        # Check ordering by distance to image centre and minimum separation
        c = np.array([128.0, 128.0])
        dists = np.linalg.norm(res.xy - c, axis=1)
        self.assertTrue(np.all(np.diff(dists) >= -1e-9))
        for i in range(len(res.xy)):
            for j in range(i + 1, len(res.xy)):
                self.assertGreaterEqual(np.linalg.norm(res.xy[i] - res.xy[j]), 0.08 * 256 - 1e-6)
        offs = normalized_offsets(res.xy, (H, W))
        self.assertEqual(offs.shape, (3, 2))
        raster = polygons_to_mask(polys, (H, W))
        self.assertGreater(float((raster & mask).sum()) / float(mask.sum()), 0.95)

    def test_regularize_building_polygon_recovers_right_angle_corners(self):
        # True rectangle rotated by 23 degrees, with beveled/chamfered corners (simulating soft mask rounding)
        ang = np.deg2rad(23.0)
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], dtype=np.float64)
        center = np.array([150.0, 148.0], dtype=np.float64)
        hw, hh = 35.0, 22.0
        true_corners = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float64) @ R.T + center
        # Replace each 90-degree corner with a short 2.5-px bevel (8 vertices with 45-degree turns)
        beveled = []
        for i in range(4):
            p_prev = true_corners[(i - 1) % 4]
            p = true_corners[i]
            p_next = true_corners[(i + 1) % 4]
            u1 = (p_prev - p) / np.linalg.norm(p_prev - p)
            u2 = (p_next - p) / np.linalg.norm(p_next - p)
            beveled.append(p + 2.2 * u1)
            beveled.append(p + 2.2 * u2)
        beveled = np.asarray(beveled, dtype=np.float64)
        reg = regularize_building_polygon(beveled, chamfer_px=6.0, ortho_snap_deg=18.0)
        self.assertEqual(len(reg), 4)
        # Every recovered corner should sit within ~1 px of the true 90-degree roof corner
        for tc in true_corners:
            d = np.min(np.linalg.norm(reg - tc[None, :], axis=1))
            self.assertLess(float(d), 1.2)
        # Edges should be mutually orthogonal (~90 degrees)
        defl, _ = _corner_stats(reg)
        self.assertTrue(np.all(np.abs(defl - 90.0) < 2.0), msg="angles: {}".format(defl))

    def test_vertex_candidates_filter_hairline_spikes_and_prefer_right_angles(self):
        H, W = 256, 256
        # Rectangle [155..205] x [130..185] with a narrow hairline spike protruding from the left wall toward center
        pts = np.array([
            [155.0, 130.0],   # clean 90-deg corner closest to center (128, 128)
            [205.0, 130.0],
            [205.0, 185.0],
            [155.0, 185.0],
            [155.0, 158.0],
            [132.0, 132.0],   # hairline spike tip (~173 deg deflection) very close to center!
            [155.0, 154.0],
        ], dtype=np.float64)
        defl, min_e = _corner_stats(pts)
        poly = BuildingPolygon(pts, [], 2500.0, 240.0, 1.0, defl, min_e, np.zeros(len(pts), dtype=bool))
        cands_xy, cands_conf = vertex_candidates([poly], (H, W), vertex_filter='reliable',
                                                 min_corner_deg=35.0, max_corner_deg=155.0)
        # The spike tip at (132, 132) must be rejected; clean 90-deg corner (155, 130) selected
        for xy in cands_xy:
            self.assertGreater(np.linalg.norm(xy - np.array([132.0, 132.0])), 15.0)
        res = select_anchors([poly], (H, W), mode='nearest_vertex')
        self.assertFalse(res.fallback)
        self.assertLess(np.linalg.norm(res.xy[0] - np.array([155.0, 130.0])), 1.0)
        # 90-deg corner confidence (1.0) > non-orthogonal bend confidence
        self.assertAlmostEqual(float(res.confidence[0]), 1.0, places=4)

    def test_consistent_multi_beats_single_spurious_corner_match(self):
        from models.geometry.pipeline import GeometryFeatures
        from models.geometry.geometric_matching import GeometryMatcher
        from models.geometry.lebesgue_core import cell_areas

        # Build synthetic 1-query vs 2-gallery GeometryFeatures (A=4 slots: slot 0 center + 3 corners)
        # Fine grid 3x8, 1 scale, 3 weight slots
        ca = cell_areas(3, 8, 1.0, 1.0)
        va_q = np.tile(ca[None, None, None], (1, 4, 1, 1, 1))
        va_g = np.tile(ca[None, None, None], (2, 4, 1, 1, 1))

        # Query has 3 distinct active corners at shift t=2 (90 deg CCW from true gallery g0)
        c1 = np.zeros((3, 8)); c1[:, 0] = [1.0, 0.5, 0.2]
        c2 = np.zeros((3, 8)); c2[:, 2] = [0.8, 0.9, 0.3]
        c3 = np.zeros((3, 8)); c3[:, 5] = [0.4, 0.7, 1.0]

        hq = np.zeros((1, 4, 1, 3, 3, 8), dtype=np.float32)
        hq[0, 1, 0, :] = np.roll(c1, 2, axis=-1)
        hq[0, 2, 0, :] = np.roll(c2, 2, axis=-1)
        hq[0, 3, 0, :] = np.roll(c3, 2, axis=-1)

        hg = np.zeros((2, 4, 1, 3, 3, 8), dtype=np.float32)
        # Gallery 0 (TRUE): all 3 corners match slightly noisy (~0.97 cosine) at the SAME shift t=2
        rng = np.random.RandomState(42)
        hg[0, 1, 0, :] = np.clip(c1 + 0.08 * rng.randn(3, 8), 0.0, None)
        hg[0, 2, 0, :] = np.clip(c2 + 0.08 * rng.randn(3, 8), 0.0, None)
        hg[0, 3, 0, :] = np.clip(c3 + 0.08 * rng.randn(3, 8), 0.0, None)

        # Gallery 1 (FALSE): 1 corner matches EXACTLY (1.00 cosine), other 2 corners completely wrong
        hg[1, 1, 0, :] = c1
        hg[1, 2, 0, :, :, 7] = 1.0
        hg[1, 3, 0, :, :, 4] = 1.0

        used_q = np.array([[True, True, True, True]])
        used_g = np.array([[True, True, True, True], [True, True, True, True]])
        conf_q = np.ones((1, 4), dtype=np.float32)
        conf_g = np.ones((2, 4), dtype=np.float32)
        off_q = np.zeros((1, 4, 2), dtype=np.float32)
        off_g = np.zeros((2, 4, 2), dtype=np.float32)

        qf = GeometryFeatures(meta={'scales': [1.0]}, keys=['q0'], hist=hq, valid_area=va_q,
                              cell_area_fine=ca, anchor_used=used_q, anchor_conf=conf_q, anchor_offset=off_q)
        gf = GeometryFeatures(meta={'scales': [1.0]}, keys=['g_true', 'g_false'], hist=hg, valid_area=va_g,
                              cell_area_fine=ca, anchor_used=used_g, anchor_conf=conf_g, anchor_offset=off_g)

        m_old = GeometryMatcher(qf, gf, num_rings=3, num_sectors=8, anchor_mode='multi_anchor',
                                rotation_mode='circular_shift', position_sigma=0.0)
        s_old, _, _ = m_old.similarity(0, [0, 1])
        # Old max-pair multi_anchor falls for the single spurious 1.00 corner on g_false!
        self.assertGreater(s_old[1], s_old[0])

        for agg in ('mean', 'conf_mean', 'sym_mean', 'top2_mean'):
            m_new = GeometryMatcher(qf, gf, num_rings=3, num_sectors=8, anchor_mode='consistent_multi',
                                    multi_agg=agg, rotation_mode='circular_shift', position_sigma=0.0)
            s_new, sh_new, _ = m_new.similarity(0, [0, 1])
            # New consistent_multi picks g_true at shared shift t=2!
            self.assertGreater(s_new[0], s_new[1], msg="failed for agg={}".format(agg))
            self.assertEqual(int(round(sh_new[0])), 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)

