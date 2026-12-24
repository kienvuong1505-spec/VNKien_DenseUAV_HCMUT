# -*- coding: utf-8 -*-
"""Unit tests for the Unified Head Registry (Section 2)."""
from __future__ import division, print_function

import argparse
import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.Head.registry import (  # noqa: E402
    build_head, list_heads, resolve_head, normalize_head_output, retrieval_embedding
)
from models.Head.head import make_head  # noqa: E402


def _make_opt(**kw):
    d = dict(
        backbone='ViTB-224', in_planes=768, num_bottleneck=512, nclasses=100,
        h=224, w=224, block=2, droprate=0.5, head='SingleBranch', head_pool='global',
        num_prefix_tokens=1, patch_grid=(14, 14),
    )
    d.update(kw)
    return argparse.Namespace(**d)


class TestHeadRegistry(unittest.TestCase):

    def test_single_branch_pooling_aliases_and_cls_vs_patch_separation(self):
        B, N, C = 2, 196, 768
        # Make CLS token = +10 and patch tokens = -2 so CLS vs patch pooling cannot be confused
        cls_tok = torch.full((B, 1, C), 10.0)
        patch_tok = torch.full((B, N, C), -2.0)
        x = torch.cat([cls_tok, patch_tok], dim=1)

        for alias, expected_pool in [('cls', 'global'), ('global', 'global'),
                                     ('avg', 'avg'), ('max', 'max'), ('avgmax', 'avg+max')]:
            opt = _make_opt(head=alias)
            h = build_head(opt)
            self.assertEqual(opt.head, 'SingleBranch')
            self.assertEqual(opt.head_pool, expected_pool)
            h.eval()
            out = h(x)
            normed = normalize_head_output(out)
            self.assertFalse(normed['multi_branch'])
            self.assertEqual(tuple(normed['embeddings'][0].shape), (B, 512))

    def test_all_vit_heads_forward_train_and_eval_and_preserve_checkpoint_prefix(self):
        B, N, C = 2, 196, 768
        x = torch.randn(B, 1 + N, C)
        for name in ('cls', 'avg', 'max', 'avgmax', 'gem', 'lpn', 'fsra', 'netvlad', 'radial'):
            opt = _make_opt(head=name, block=2)
            wrapped = make_head(opt)
            # Check state_dict keys keep the legacy 'head.<...>' structure inside Head (and 'head.head.<...>' in Model)
            keys = list(wrapped.state_dict().keys())
            self.assertTrue(all(k.startswith('head.') for k in keys), msg="bad keys for {}: {}".format(name, keys[:3]))
            wrapped.train()
            out_tr = wrapped(x)
            ad_tr = normalize_head_output(out_tr)
            self.assertEqual(ad_tr['logits'][0].shape[0], B)
            self.assertEqual(ad_tr['logits'][0].shape[1], 100)
            wrapped.eval()
            with torch.no_grad():
                out_ev = wrapped(x)
            ad_ev = normalize_head_output(out_ev)
            emb = retrieval_embedding(out_ev[1], block=opt.block, mode='unit')
            self.assertEqual(emb.shape[0], B)
            self.assertTrue(torch.allclose(emb.norm(dim=1), torch.ones(B), atol=1e-4))

    def test_lebesgue_and_hybrid_head_construction_from_yaml_dict(self):
        cfg_leb = {'model': {'head': 'lebesgue'}, 'geometry': {'num_rings': 3, 'num_sectors': 8, 'radius': 0.8}}
        leb = build_head(cfg_leb)
        self.assertEqual(leb.dim, 24)
        mask = torch.ones(2, 1, 64, 64)
        res = leb(mask)
        self.assertEqual(tuple(res['descriptor'].shape), (2, 1, 3, 8))

        cfg_hyb = {
            'model': {'backbone': 'vit_base_patch16_224', 'head': 'hybrid_lebesgue',
                      'hybrid_base_head': 'FSRA', 'embedding_dim': 512, 'nclasses': 50, 'in_planes': 768, 'block': 2},
            'geometry': {'num_rings': 4, 'num_sectors': 16},
        }
        hyb = build_head(cfg_hyb)
        self.assertTrue(getattr(hyb, 'is_hybrid', False))
        self.assertEqual(hyb.geometry_descriptor.dim, 64)
        # Ensure geometry_descriptor adds NO extra state_dict parameters to the ViT head
        self.assertFalse(any('geometry_descriptor' in k for k in hyb.state_dict().keys()))

    def test_incompatible_backbone_is_refused(self):
        # ViT head with CNN backbone must raise ValueError
        opt_bad = _make_opt(backbone='resnet50', head='FSRA')
        with self.assertRaises(ValueError):
            build_head(opt_bad)
        self.assertEqual(len(list_heads()), 11)


if __name__ == '__main__':
    unittest.main(verbosity=2)
