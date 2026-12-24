"""Unit tests for GeoNeighborBatchSampler, sampler/loss resolution, and unified DenseUAV defaults."""

import math
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from datasets.geo_sampler import GeoNeighborBatchSampler
from datasets.geo_utils import build_neighbors, haversine_m
from datasets.make_dataloader import has_geo_loss, resolve_sampler
from tool.config import LEGACY_DEFAULTS, config_to_opt, load_config
import train as train_mod


def _synthetic_grid(rows=12, cols=12, spacing_m=20.0, radius_m=60.0, min_dist_m=1.0):
    pts = []
    for r in range(rows):
        for c in range(cols):
            lat = 30.3 + r * spacing_m / 111319.49
            lon = 120.3 + c * spacing_m / (111319.49 * math.cos(math.radians(30.3)))
            pts.append([lat, lon])
    ll = np.asarray(pts, dtype=np.float64)
    nb, nd, _, _ = build_neighbors(ll, np.ones(len(ll), dtype=bool), radius_m, min_dist_m)
    return ll, nb, nd


class TestGeoNeighborBatchSampler(unittest.TestCase):
    def test_batch_invariants_and_determinism(self):
        ll, nb, nd = _synthetic_grid()
        for batch_size in (4, 6, 16):
            for ratio in (0.5, 1.0):
                sampler = GeoNeighborBatchSampler(
                    len(ll), nb, batch_size=batch_size, batch_ratio=ratio,
                    neighbor_dists=nd, seed=666,
                )
                self.assertIn('GeoNeighborBatchSampler', sampler.describe())
                self.assertIn('with_replacement=False', sampler.describe())

                batches, st = sampler.plan_epoch(0)
                self.assertEqual(len(batches), len(ll) // batch_size)
                self.assertGreater(st['coverage'], 0.95)
                for b in batches:
                    self.assertEqual(len(b), batch_size)
                    self.assertEqual(len(set(b)), batch_size)
                    pairs = sum(
                        1
                        for i in range(batch_size)
                        for j in range(i + 1, batch_size)
                        if haversine_m(ll[b[i], 0], ll[b[i], 1], ll[b[j], 0], ll[b[j], 1]) <= 60.0
                    )
                    self.assertGreaterEqual(pairs, sampler.n_groups)

                batches_repeat, _ = sampler.plan_epoch(0)
                self.assertEqual(batches, batches_repeat)

                batches_next, _ = sampler.plan_epoch(1)
                self.assertNotEqual(batches, batches_next)

                flat = list(iter(sampler))
                self.assertEqual(len(flat), len(sampler))

    def test_inverse_weighting_and_sparse_anchors(self):
        ll, nb, nd = _synthetic_grid(rows=4, cols=4)
        sparse_nb = [nb[i] if i < 4 else [] for i in range(len(ll))]
        sparse_nd = [nd[i] if i < 4 else np.empty(0, dtype=np.float32) for i in range(len(ll))]
        sampler = GeoNeighborBatchSampler(
            len(ll), sparse_nb, batch_size=8, batch_ratio=0.5,
            partner='inverse', neighbor_dists=sparse_nd, seed=7,
        )
        batches, st = sampler.plan_epoch(0)
        self.assertEqual(st['num_batches'], len(ll) // 8)
        for b in batches:
            self.assertEqual(len(b), 8)
            self.assertEqual(len(set(b)), 8)


class TestSamplerAndLossResolution(unittest.TestCase):
    def _opt(self, **kwargs):
        defaults = dict(
            exp='custom',
            sampler='auto',
            cont_weight=0.0,
            loss_cfg={},
        )
        defaults.update(kwargs)
        return SimpleNamespace(**defaults)

    def test_has_geo_loss_from_yaml_loss_cfg(self):
        self.assertFalse(has_geo_loss(self._opt()))
        self.assertTrue(has_geo_loss(self._opt(cont_weight=0.1)))
        self.assertTrue(has_geo_loss(self._opt(
            loss_cfg={'continuous': {'enabled': True, 'weight': 0.1}}
        )))
        self.assertFalse(has_geo_loss(self._opt(
            loss_cfg={'continuous': {'enabled': False, 'weight': 0.1}}
        )))

    def test_resolve_sampler_modes_and_removed_bootstrap(self):
        self.assertEqual(
            resolve_sampler(self._opt(
                sampler='auto',
                loss_cfg={'continuous': {'enabled': True, 'weight': 0.1}},
            )),
            'geo',
        )
        self.assertEqual(resolve_sampler(self._opt(sampler='auto')), 'random')
        self.assertEqual(resolve_sampler(self._opt(sampler='random')), 'random')
        self.assertEqual(resolve_sampler(self._opt(sampler='geo')), 'geo')
        for removed in ('geo_bootstrap', 'bootstrap'):
            with self.assertRaises(ValueError):
                resolve_sampler(self._opt(sampler=removed))


class TestUnifiedDenseUAVDefaults(unittest.TestCase):
    def test_train_cli_config_and_legacy_yaml_agree(self):
        opt = train_mod.get_parse([])
        cfg_opt = config_to_opt(load_config(os.path.join(ROOT, 'configs', 'denseuav_legacy.yaml')),
                                require_data=False)
        shared_keys = (
            'batchsize', 'num_worker', 'lr', 'num_epochs', 'lr_milestones', 'droprate',
            'num_bottleneck', 'block', 'h', 'w', 'pad', 'rr', 'ra', 're', 'cj',
            'erasing_p', 'sample_num', 'cls_loss', 'feature_loss', 'kl_loss', 'seed',
            'geo_batch_ratio', 'geo_radius',
        )
        for k in shared_keys:
            self.assertEqual(getattr(opt, k), LEGACY_DEFAULTS[k], msg='train.py vs LEGACY_DEFAULTS for {}'.format(k))
            self.assertEqual(getattr(cfg_opt, k), LEGACY_DEFAULTS[k], msg='denseuav_legacy.yaml vs LEGACY_DEFAULTS for {}'.format(k))
        self.assertEqual(opt.backbone, 'ViTB-224')
        self.assertEqual(opt.head, 'FSRA')
        self.assertEqual(cfg_opt.backbone, 'ViTS-224')
        self.assertEqual(cfg_opt.head, 'FSRA')


if __name__ == '__main__':
    unittest.main(verbosity=2)
