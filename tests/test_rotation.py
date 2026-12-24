# -*- coding: utf-8 -*-
"""Unit tests for rotation alignment and GeometryMatcher (Section 7)."""
from __future__ import division, print_function

import math
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.geometry.rotation_alignment import (  # noqa: E402
    roll_sectors, rotation_match, shift_to_degrees, heading_to_shift,
    rotate_mask, refine_by_mask_rotation
)
from models.geometry.lebesgue_core import raster_descriptor, cell_areas  # noqa: E402
from models.geometry.pipeline import GeometryFeatures  # noqa: E402
from models.geometry.geometric_matching import GeometryMatcher  # noqa: E402


class TestRotationAlignment(unittest.TestCase):

    def test_roll_sectors_shifts_angular_axis_only(self):
        rng = np.random.default_rng(42)
        w = rng.uniform(0.1, 2.0, size=(3, 8))
        rolled = roll_sectors(w, 3)
        self.assertEqual(rolled.shape, (3, 8))
        # Radial sums must stay identical per ring
        self.assertTrue(np.allclose(w.sum(axis=1), rolled.sum(axis=1)))
        for k in range(3):
            for j in range(8):
                self.assertAlmostEqual(rolled[k, j], w[k, (j - 3) % 8])

    def test_circular_shift_recovers_exact_sector_shift_and_unit_cosine(self):
        rng = np.random.default_rng(7)
        g = rng.uniform(0.2, 5.0, size=(4, 16))
        for true_shift in (0, 3, 9, 15):
            q = roll_sectors(g, true_shift)
            score_none, _ = rotation_match(q, g, mode='none')
            score_circ, shift_est = rotation_match(q, g, mode='circular_shift')
            self.assertAlmostEqual(float(score_circ), 1.0, places=9)
            self.assertEqual(int(round(float(shift_est))), true_shift)
            if true_shift != 0:
                self.assertGreater(float(score_circ), float(score_none))
            deg = shift_to_degrees(shift_est, 16)
            self.assertAlmostEqual(float(heading_to_shift(deg, 16)), float(true_shift), places=9)

    def test_interpolated_alignment_for_non_integer_sector_rotation(self):
        H, W = 256, 256
        R = 90.0
        anchor = (128.0, 128.0)
        mask_g = np.zeros((H, W), dtype=np.float32)
        mask_g[70:115, 140:205] = 1.0
        mask_g[145:195, 80:120] = 1.0
        # Rotate by 33.75 deg (= 0.75 sector for 8 sectors, where 1 sector = 45 deg)
        rot_q, valid_q = rotate_mask(mask_g, 33.75, center_xy=anchor)
        wg, _ = raster_descriptor(mask_g, anchor, R, n_rings=3, n_sectors=8, weight='linear')
        wq, _ = raster_descriptor(rot_q, anchor, R, n_rings=3, n_sectors=8, weight='linear', valid=valid_q)

        s_none, _ = rotation_match(wq, wg, mode='none')
        s_circ, _ = rotation_match(wq, wg, mode='circular_shift')
        s_interp, sh_interp = rotation_match(wq, wg, mode='interpolated', upsample=8)
        self.assertGreater(float(s_circ), float(s_none))
        self.assertGreaterEqual(float(s_interp), float(s_circ) - 1e-3)
        self.assertLess(abs(float(sh_interp) - 0.75), 0.25)

        # Refine by mask rotation recovers the 33.75 deg angle closely
        s_ref, ang_ref = refine_by_mask_rotation(rot_q, anchor, wg, sh_interp, 3, 8, R,
                                                 weight='linear', q_valid=valid_q, steps=7)
        self.assertGreater(s_ref, 0.98)
        self.assertLess(abs(ang_ref - 33.75), 5.0)

    def test_rotate_mask_marks_out_of_frame_corners_invalid(self):
        H, W = 128, 128
        full_ones = np.ones((H, W), dtype=np.float32)
        rot, valid = rotate_mask(full_ones, 45.0, center_xy=(64.0, 64.0))
        # Corners come from outside the frame -> valid == 0 there
        self.assertEqual(float(valid[0, 0]), 0.0)
        self.assertEqual(float(valid[0, -1]), 0.0)
        self.assertEqual(float(valid[-1, 0]), 0.0)
        self.assertEqual(float(valid[-1, -1]), 0.0)
        self.assertEqual(float(valid[64, 64]), 1.0)

    def test_geometry_matcher_multi_anchor_and_scale(self):
        rng = np.random.default_rng(11)
        # 2 queries, 3 gallery items, A=4 anchor slots, S=1 scale, 3 weights, fine grid 12x16
        hist_g = rng.uniform(0.05, 1.0, size=(3, 4, 1, 3, 12, 16)).astype(np.float32)
        hist_q = rng.uniform(0.05, 1.0, size=(2, 4, 1, 3, 12, 16)).astype(np.float32)
        # Make query 0 slot 2 match gallery 1 slot 1 rotated by 4 fine sectors (= 2 coarse sectors of 8)
        hist_q[0, 2, 0] = np.roll(hist_g[1, 1, 0], 4, axis=-1)
        ca = cell_areas(12, 16, 1.0, 1.0)
        va_q = np.broadcast_to(ca, (2, 4, 1, 12, 16)).copy().astype(np.float32)
        va_g = np.broadcast_to(ca, (3, 4, 1, 12, 16)).copy().astype(np.float32)
        used_q = np.ones((2, 4), dtype=bool)
        used_g = np.ones((3, 4), dtype=bool)
        off_q = np.zeros((2, 4, 2), dtype=np.float32)
        off_g = np.zeros((3, 4, 2), dtype=np.float32)

        qf = GeometryFeatures(
            keys=['q0', 'q1'], hist=hist_q, valid_area=va_q, cell_area_fine=ca,
            anchor_xy=np.zeros((2, 4, 2)), anchor_used=used_q, anchor_conf=np.ones((2, 4)),
            anchor_offset=off_q, fallback=np.zeros(2, dtype=bool), reliability=np.ones(2),
            meta=dict(scales=[1.0], beta=1.0))
        gf = GeometryFeatures(
            keys=['g0', 'g1', 'g2'], hist=hist_g, valid_area=va_g, cell_area_fine=ca,
            anchor_xy=np.zeros((3, 4, 2)), anchor_used=used_g, anchor_conf=np.ones((3, 4)),
            anchor_offset=off_g, fallback=np.zeros(3, dtype=bool), reliability=np.ones(3),
            meta=dict(scales=[1.0], beta=1.0))

        matcher = GeometryMatcher(qf, gf, num_rings=3, num_sectors=8, weight_function='linear',
                                  anchor_mode='multi_anchor', rotation_mode='circular_shift', position_sigma=0.35)
        scores, shifts, info = matcher.similarity(0, [0, 1, 2])
        self.assertEqual(int(np.argmax(scores)), 1)
        self.assertAlmostEqual(float(scores[1]), 1.0, places=5)
        self.assertAlmostEqual(float(shifts[1]), 2.0, places=5)
        self.assertEqual(int(info['q_anchor'][1]), 2)
        self.assertEqual(int(info['g_anchor'][1]), 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
