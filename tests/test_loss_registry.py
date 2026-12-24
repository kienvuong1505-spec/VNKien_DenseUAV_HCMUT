# -*- coding: utf-8 -*-
"""Unit tests for the Unified Loss Registry and LossManager (Section 3)."""
from __future__ import division, print_function

import argparse
import os
import sys
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from losses.registry import build_losses, build_training_loss  # noqa: E402
from losses.loss import Loss as LegacyLoss  # noqa: E402
from tool.config import load_config, config_to_opt  # noqa: E402


class _DummyGeoMeta(object):
    def __init__(self, n_classes=20):
        # Spread classes 15m apart in latitude (~0.000135 deg) so adjacent classes are within 60m
        lats = 30.0 + np.arange(n_classes, dtype=np.float64) * 0.000135
        lons = np.full(n_classes, 120.0, dtype=np.float64)
        self.latlon = np.stack([lats, lons], axis=1)


class TestLossRegistry(unittest.TestCase):

    def test_denseuav_legacy_config_matches_original_loss_numerically(self):
        torch.manual_seed(0)
        B, K, D = 6, 20, 64
        # Multi-branch output (like FSRA block=2 -> 3 branches)
        cls_sat = [torch.randn(B, K, requires_grad=True) for _ in range(3)]
        feat_sat = [torch.randn(B, D, requires_grad=True) for _ in range(3)]
        cls_dro = [torch.randn(B, K, requires_grad=True) for _ in range(3)]
        feat_dro = [torch.randn(B, D, requires_grad=True) for _ in range(3)]
        labels = torch.arange(B, dtype=torch.long)

        cfg = load_config(os.path.join(ROOT, 'configs', 'denseuav_legacy.yaml'))
        opt = config_to_opt(cfg, require_data=False)
        opt.nclasses = K

        legacy = LegacyLoss(opt)
        mgr = build_losses(cfg, nclasses=K)

        ld_old = legacy((cls_sat, feat_sat), (cls_dro, feat_dro), labels, labels, return_dict=True)
        ld_new = mgr((cls_sat, feat_sat), (cls_dro, feat_dro), labels, labels, return_dict=True)

        self.assertTrue(torch.allclose(ld_old['cls_loss'], ld_new['cls_loss'], atol=1e-6))
        self.assertTrue(torch.allclose(ld_old['triplet_loss'], ld_new['triplet_loss'], atol=1e-6))
        self.assertTrue(torch.allclose(ld_old['kl_loss'], ld_new['kl_loss'], atol=1e-6))
        self.assertTrue(torch.allclose(ld_old['loss'], ld_new['loss'], atol=1e-6))

    def test_enable_disable_and_raw_vs_weighted_logging(self):
        B, K, D = 4, 10, 32
        out_sat = (torch.randn(B, K), torch.randn(B, D))
        out_dro = (torch.randn(B, K), torch.randn(B, D))
        labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        geo = _DummyGeoMeta(K)

        loss_cfg = {
            'loss': {
                'cross_entropy': {'enabled': True, 'weight': 2.0, 'type': 'CELoss'},
                'weighted_triplet': {'enabled': False, 'weight': 1.0},
                'mutual_kl': {'enabled': True, 'weight': 0.5, 'mode': 'paper_symmetric'},
                'continuous': {'enabled': True, 'weight': 0.1, 'variant': 'main'},
            }
        }
        mgr = build_losses(loss_cfg, geo_meta=geo, nclasses=K)
        self.assertEqual(mgr.enabled, ['cross_entropy', 'mutual_kl', 'continuous'])
        self.assertNotIn('weighted_triplet', mgr.terms)

        total = mgr((out_sat, out_dro), {'labels': labels})
        self.assertTrue(torch.isfinite(total))
        bd = mgr.last
        self.assertNotIn('weighted_triplet', bd.raw)
        for name, w in [('cross_entropy', 2.0), ('mutual_kl', 0.5), ('continuous', 0.1)]:
            self.assertTrue(torch.allclose(bd.weighted[name], bd.raw[name] * w, atol=1e-6))
        expected_total = sum(bd.weighted.values())
        self.assertTrue(torch.allclose(total, expected_total, atol=1e-6))

    def test_mutual_kl_paper_symmetric_vs_legacy_implementation(self):
        B, K, D = 4, 8, 16
        s_logits = torch.randn(B, K)
        d_logits = torch.randn(B, K)
        feat = torch.randn(B, D)
        labels = torch.arange(B)

        m_leg = build_losses({'mutual_kl': {'enabled': True, 'weight': 1.0, 'mode': 'legacy_implementation'}})
        m_sym = build_losses({'mutual_kl': {'enabled': True, 'weight': 1.0, 'mode': 'paper_symmetric'}})
        l1 = m_leg(((s_logits, feat), (d_logits, feat)), {'labels': labels})
        l2 = m_sym(((s_logits, feat), (d_logits, feat)), {'labels': labels})
        # Swap student and teacher: symmetric KL is invariant, one-direction KL is not
        l1_swap = m_leg(((d_logits, feat), (s_logits, feat)), {'labels': labels})
        l2_swap = m_sym(((d_logits, feat), (s_logits, feat)), {'labels': labels})
        self.assertFalse(torch.allclose(l1, l1_swap))
        self.assertTrue(torch.allclose(l2, l2_swap, atol=1e-6))
        self.assertTrue(torch.allclose(l1 + l1_swap, l2, atol=1e-6))

    def test_no_nan_when_no_negative_or_geographic_pairs_exist(self):
        B, K, D = 4, 10, 16
        out_sat = (torch.randn(B, K, requires_grad=True), torch.randn(B, D, requires_grad=True))
        out_dro = (torch.randn(B, K, requires_grad=True), torch.randn(B, D, requires_grad=True))
        # All samples have the SAME label -> no negative pairs in batch and no cross-class geo pairs
        same_labels = torch.zeros(B, dtype=torch.long)
        geo = _DummyGeoMeta(K)
        mgr = build_losses({
            'weighted_triplet': {'enabled': True, 'weight': 1.0},
            'triplet': {'enabled': True, 'weight': 1.0},
            'continuous': {'enabled': True, 'weight': 0.1, 'variant': 'main'},
        }, geo_meta=geo)
        total = mgr((out_sat, out_dro), {'labels': same_labels})
        self.assertTrue(torch.isfinite(total))
        self.assertEqual(float(total.detach()), 0.0)

    def test_incompatible_loss_with_descriptor_only_head_is_refused(self):
        cfg = {
            'model': {'head': 'lebesgue'},
            'loss': {'cross_entropy': {'enabled': True, 'weight': 1.0}},
        }
        with self.assertRaises(ValueError):
            build_losses(cfg)
        # With on_incompatible='skip', incompatible terms are dropped cleanly
        cfg['loss']['on_incompatible'] = 'skip'
        mgr = build_losses(cfg)
        self.assertEqual(len(mgr.enabled), 0)

    def test_build_training_loss_selects_legacy_or_manager(self):
        cfg = load_config(os.path.join(ROOT, 'configs', 'vit_radial.yaml'))
        opt = config_to_opt(cfg, require_data=False)
        opt.nclasses = 10
        mgr = build_training_loss(opt, geo_meta=_DummyGeoMeta(10))
        self.assertEqual(mgr.enabled, ['cross_entropy', 'weighted_triplet', 'mutual_kl'])


if __name__ == '__main__':
    unittest.main(verbosity=2)

