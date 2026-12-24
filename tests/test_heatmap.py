# -*- coding: utf-8 -*-
"""Unit tests for tool/visual/heatmap.py."""
import os
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

from models.Head.RadialDecayRingHead import RadialDecayRingHead
from tool.visual.heatmap import extract_patch_heatmap, overlay_heatmap, render_single_pair_figure


class _DummyBackbone(nn.Module):
    def __init__(self, dim=32, side=14):
        super().__init__()
        self.dim = dim
        self.side = side
        self.proj = nn.Linear(3, dim)

    def forward(self, x):
        b = x.size(0)
        pooled = torch.nn.functional.adaptive_avg_pool2d(x, (self.side, self.side))
        patches = self.proj(pooled.permute(0, 2, 3, 1).reshape(b, self.side * self.side, 3))
        cls_tok = patches.mean(dim=1, keepdim=True)
        return torch.cat([cls_tok, patches], dim=1)


class _DummyOpt(object):
    block = 2
    in_planes = 32
    nclasses = 10
    droprate = 0.0
    num_bottleneck = 16
    num_prefix_tokens = 1


class _DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.opt = _DummyOpt()
        self.backbone = _DummyBackbone(dim=self.opt.in_planes, side=14)
        self.head = RadialDecayRingHead(self.opt)


class TestHeatmapModule(unittest.TestCase):
    def test_extract_and_render(self):
        model = _DummyModel().eval()
        x = torch.randn(1, 3, 224, 224)
        out = extract_patch_heatmap(model, x, reduction='mean')
        self.assertEqual(out['heatmap'].shape, (14, 14))
        self.assertIsNotNone(out['ring_masks'])
        self.assertEqual(out['ring_masks'].shape, (2, 14, 14))
        self.assertTrue(0.0 <= float(out['heatmap'].min()) <= float(out['heatmap'].max()) <= 1.0 + 1e-6)

        rgb = np.full((224, 224, 3), 120, dtype=np.uint8)
        blended = overlay_heatmap(rgb, out['heatmap'], alpha=0.45)
        self.assertEqual(blended.shape, (224, 224, 3))
        self.assertEqual(blended.dtype, np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            fig_path = os.path.join(tmp, 'pair_heatmap.png')
            render_single_pair_figure('002256', rgb, rgb, out, out, fig_path)
            self.assertTrue(os.path.isfile(fig_path))
            self.assertGreater(os.path.getsize(fig_path), 1000)


if __name__ == '__main__':
    unittest.main()
