# -*- coding: utf-8 -*-
"""Mandatory analytical and numerical unit tests for the Lebesgue Building Descriptor (Section 13).

Covers all 10 required analytical/numerical properties:
  1. Empty mask -> zero vector.
  2. Full mask -> exact ring-sector cell areas.
  3. Binary sector mask -> matches sector area formula.
  4. Annular sector -> exact area A = 0.5 * (R2^2 - R1^2) * (theta2 - theta1).
  5. Linear & exponential decay -> match analytical antiderivatives.
  6. Rotation by 90 deg -> descriptor shifts circularly along the sector axis by N_theta / 4.
  7. Shifting anchor x* -> geometric change & joint translation invariance.
  8. Raster Integral converges to the analytical integral as resolution/supersample increases,
     and cross-checks against Backend B (Shapely polygon intersection + quadrature).
  9. No NaN / Inf on empty mask, l2-normalised zero mask, or zero valid-pixel mask.
 10. CPU / GPU and NumPy / PyTorch consistency (including boundary pixels on diagonal theta = pi/4).
"""
from __future__ import division, print_function

import math
import os
import sys
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.geometry.lebesgue_core import (  # noqa: E402
    TWO_PI, cell_areas, analytic_full_mask, analytic_annular_sector,
    raster_descriptor, polygon_descriptor, normalize_descriptor, resolve_radius
)
from models.geometry.lebesgue_descriptor import (  # noqa: E402
    LebesgueBuildingDescriptor, raster_descriptor_torch, raster_fine_histogram_torch, coarsen
)


class TestLebesgueIntegrals(unittest.TestCase):

    def test_01_empty_mask_is_zero(self):
        H, W = 256, 256
        mask = np.zeros((H, W), dtype=np.float64)
        w, va = raster_descriptor(mask, (128.0, 128.0), 100.0, n_rings=3, n_sectors=8, weight='linear')
        self.assertEqual(w.shape, (3, 8))
        self.assertTrue(np.all(w == 0.0))
        self.assertFalse(np.isnan(w).any())
        self.assertTrue(np.all(va > 0.0))

    def test_02_full_mask_matches_cell_areas(self):
        H, W = 400, 400
        R = 150.0
        anchor = (200.0, 200.0)
        mask = np.ones((H, W), dtype=np.float64)
        w, va = raster_descriptor(mask, anchor, R, n_rings=3, n_sectors=8, weight='uniform', supersample=4)
        exact = cell_areas(3, 8, R)
        rel_err = np.max(np.abs(w - exact) / exact)
        self.assertLess(rel_err, 5e-3)
        self.assertTrue(np.allclose(w, va, atol=1e-9))

    def test_03_binary_sector_mask(self):
        H, W = 400, 400
        R = 150.0
        ax, ay = 200.0, 200.0
        yy, xx = np.mgrid[0:H, 0:W] + 0.5
        dx, dy = xx - ax, yy - ay
        r = np.hypot(dx, dy)
        theta = np.mod(np.arctan2(-dy, dx), TWO_PI)
        # Single sector j=0: theta in [0, 2*pi/8)
        dtheta = TWO_PI / 8.0
        mask = ((r < R) & (theta >= 0.0) & (theta < dtheta)).astype(np.float64)
        w, _ = raster_descriptor(mask, (ax, ay), R, n_rings=3, n_sectors=8, weight='uniform', supersample=4)
        expected_sector_area = 0.5 * (R ** 2) * dtheta
        self.assertLess(abs(w[:, 0].sum() - expected_sector_area) / expected_sector_area, 1e-2)
        # Other sectors should be near zero (only sub-pixel boundary touches)
        self.assertLess(w[:, 1:].sum() / expected_sector_area, 5e-3)

    def test_04_annular_sector_exact_formula(self):
        H, W = 400, 400
        R = 150.0
        ax, ay = 200.0, 200.0
        r1, r2 = 50.0, 100.0
        t1, t2 = math.pi / 4.0, math.pi / 2.0
        yy, xx = np.mgrid[0:H, 0:W] + 0.5
        dx, dy = xx - ax, yy - ay
        r = np.hypot(dx, dy)
        theta = np.mod(np.arctan2(-dy, dx), TWO_PI)
        mask = ((r >= r1) & (r < r2) & (theta >= t1) & (theta < t2)).astype(np.float64)
        w, _ = raster_descriptor(mask, (ax, ay), R, n_rings=3, n_sectors=8, weight='uniform', supersample=4)
        exact_area = 0.5 * (r2 ** 2 - r1 ** 2) * (t2 - t1)
        self.assertAlmostEqual(exact_area, analytic_annular_sector(r1, r2, t1, t2, R, 'uniform'), places=9)
        # Ring k=1 is [50, 100), sector j=1 is [pi/4, pi/2)
        self.assertLess(abs(w[1, 1] - exact_area) / exact_area, 1e-2)
        self.assertLess(abs(w.sum() - exact_area) / exact_area, 1e-2)

    def test_05_linear_and_exponential_decay_match_analytic_primitives(self):
        H, W = 400, 400
        R = 150.0
        anchor = (200.0, 200.0)
        mask = np.ones((H, W), dtype=np.float64)
        for weight, beta in [('linear', 1.0), ('exponential', 1.5), ('exponential', 0.0)]:
            w, _ = raster_descriptor(mask, anchor, R, n_rings=3, n_sectors=8,
                                     weight=weight, beta=beta, supersample=4)
            ref = analytic_full_mask(3, 8, R, weight=weight, beta=beta)
            rel_err = np.max(np.abs(w - ref) / ref)
            self.assertLess(rel_err, 6e-3, msg="failed for weight={}, beta={}".format(weight, beta))

    def test_06_rotation_90_deg_shifts_sectors_not_rings(self):
        H, W = 300, 300
        R = 110.0
        anchor = (150.0, 150.0)
        yy, xx = np.mgrid[0:H, 0:W] + 0.5
        dx, dy = xx - anchor[0], yy - anchor[1]
        r = np.hypot(dx, dy)
        theta = np.mod(np.arctan2(-dy, dx), TWO_PI)
        mask = ((r >= 30.0) & (r < 95.0) & (theta >= 0.15) & (theta < 1.1)).astype(np.float64)
        for n_sectors in (8, 16):
            w0, _ = raster_descriptor(mask, anchor, R, n_rings=3, n_sectors=n_sectors, weight='linear')
            # np.rot90 rotates image content 90 degrees counter-clockwise around center (150, 150)
            w90, _ = raster_descriptor(np.rot90(mask).copy(), anchor, R, n_rings=3, n_sectors=n_sectors, weight='linear')
            shift = n_sectors // 4
            rolled = np.roll(w0, shift, axis=1)
            self.assertTrue(np.allclose(rolled, w90, atol=1e-6))

    def test_07_anchor_shift_changes_descriptor_and_joint_translation_is_invariant(self):
        H, W = 256, 256
        R = 80.0
        mask = np.zeros((H, W), dtype=np.float64)
        mask[90:150, 110:180] = 1.0
        w_a, _ = raster_descriptor(mask, (128.0, 128.0), R, n_rings=3, n_sectors=8, weight='linear')
        w_b, _ = raster_descriptor(mask, (108.0, 140.0), R, n_rings=3, n_sectors=8, weight='linear')
        # Moving anchor relative to the building changes the descriptor
        self.assertGreater(np.linalg.norm(w_a - w_b), 10.0)
        # Translating BOTH mask and anchor by an integer pixel vector leaves the integral identical
        dx_i, dy_i = 15, -12
        mask_shifted = np.zeros_like(mask)
        mask_shifted[90 + dy_i:150 + dy_i, 110 + dx_i:180 + dx_i] = 1.0
        w_shifted, _ = raster_descriptor(mask_shifted, (128.0 + dx_i, 128.0 + dy_i), R,
                                         n_rings=3, n_sectors=8, weight='linear')
        self.assertTrue(np.allclose(w_a, w_shifted, atol=1e-9))

    def test_08_convergence_with_supersample_and_polygon_backend_crosscheck(self):
        H, W = 300, 300
        R = 110.0
        anchor = (150.0, 150.0)
        exact = analytic_full_mask(3, 8, R, weight='linear')
        errs = []
        for s in (1, 2, 4, 8):
            w, _ = raster_descriptor(np.ones((H, W)), anchor, R, 3, 8, weight='linear', supersample=s)
            errs.append(float(np.max(np.abs(w - exact))))
        # Error strictly decreases as supersample increases
        self.assertGreater(errs[0], errs[1])
        self.assertGreater(errs[1], errs[2])
        self.assertGreater(errs[2], errs[3])

        # Cross-check Backend A (raster) vs Backend B (Shapely polygon intersection) on a rectangle
        rect = np.array([[160.0, 90.0], [240.0, 90.0], [240.0, 190.0], [160.0, 190.0]], dtype=np.float64)
        yy, xx = np.mgrid[0:H, 0:W]
        rect_mask = ((xx >= 160) & (xx < 240) & (yy >= 90) & (yy < 190)).astype(np.float64)
        for wf in ('uniform', 'linear', 'exponential'):
            w_ras, _ = raster_descriptor(rect_mask, anchor, R, 3, 8, weight=wf, beta=1.0, supersample=4)
            w_poly = polygon_descriptor([rect], anchor, R, 3, 8, weight=wf, beta=1.0, radial_quadrature=16)
            rel = np.max(np.abs(w_ras - w_poly)) / np.max(w_poly)
            self.assertLess(rel, 1.5e-2, msg="raster vs polygon mismatch for weight={}".format(wf))

    def test_09_no_nan_on_empty_or_invalid_masks_and_normalizations(self):
        desc_mod = LebesgueBuildingDescriptor(num_rings=3, num_sectors=8, radius=0.8,
                                              weight_function='linear', normalization='l2', supersample=1)
        empty = torch.zeros(2, 1, 128, 128)
        valid_zero = torch.zeros(2, 128, 128)
        for norm in ('raw', 'cell_average', 'l2'):
            desc_mod.normalization = norm
            out = desc_mod(empty, valid=valid_zero)
            self.assertFalse(torch.isnan(out['descriptor']).any())
            self.assertFalse(torch.isinf(out['descriptor']).any())
            self.assertTrue(torch.all(out['descriptor'] == 0))
            w_np = normalize_descriptor(np.zeros((3, 8)), mode=norm, cell_area=cell_areas(3, 8, 50.0))
            self.assertFalse(np.isnan(w_np).any())
        with self.assertRaises(ValueError):
            resolve_radius(50.0, 'metric', (128, 128), gsd=None)

    def test_10_cpu_gpu_and_numpy_torch_consistency_including_boundary_pixels(self):
        H, W = 256, 256
        R = 96.0
        # Anchor at exact integer pixel corner (128.0, 128.0) creates exact diagonal pixels (theta = pi/4)
        anchor = (128.0, 128.0)
        yy, xx = np.mgrid[0:H, 0:W] + 0.5
        dx, dy = xx - anchor[0], yy - anchor[1]
        r = np.hypot(dx, dy)
        th = np.mod(np.arctan2(-dy, dx), TWO_PI)
        mask = ((r < 85.0) & (th >= 0.1) & (th < math.pi / 3.0)).astype(np.float32)

        w_np, va_np = raster_descriptor(mask, anchor, R, n_rings=3, n_sectors=8, weight='linear', supersample=1)
        mt = torch.from_numpy(mask[None])
        at = torch.tensor([[anchor]], dtype=torch.float32)
        w_cpu, va_cpu = raster_descriptor_torch(mt, at, R, n_rings=3, n_sectors=8, weight='linear', supersample=1)
        self.assertTrue(np.allclose(w_np, w_cpu[0, 0].numpy(), rtol=1e-5, atol=1e-4))
        self.assertTrue(np.allclose(va_np, va_cpu[0, 0].numpy(), rtol=1e-5, atol=1e-4))

        # Fine histogram + coarsen matches direct 3x8 computation
        h_cpu, _ = raster_fine_histogram_torch(mt, at, R, fine_rings=12, fine_sectors=16,
                                               weights=(('uniform', 1.0), ('linear', 1.0), ('exponential', 1.0)))
        w_coarsened = coarsen(h_cpu[:, :, 1], 3, 8)[0, 0].numpy()
        self.assertTrue(np.allclose(w_np, w_coarsened, rtol=1e-5, atol=1e-4))

        if torch.cuda.is_available():
            w_gpu, _ = raster_descriptor_torch(mt.cuda(), at.cuda(), R, n_rings=3, n_sectors=8,
                                               weight='linear', supersample=1)
            h_gpu, _ = raster_fine_histogram_torch(mt.cuda(), at.cuda(), R, fine_rings=12, fine_sectors=16,
                                                   weights=(('uniform', 1.0), ('linear', 1.0), ('exponential', 1.0)))
            self.assertTrue(torch.allclose(w_cpu, w_gpu.cpu(), rtol=1e-5, atol=1e-4))
            self.assertTrue(torch.allclose(h_cpu, h_gpu.cpu(), rtol=1e-5, atol=1e-4))


if __name__ == '__main__':
    unittest.main(verbosity=2)
