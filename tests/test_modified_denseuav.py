# -*- coding: utf-8 -*-
"""Unit / integration tests for the modified DenseUAV (CPU friendly, no download).

    python tests/test_modified_denseuav.py [--data_root <DenseUAV root>] [--fast]

--data_root enables the tests on the REAL train GPS file (neighbour construction,
sampler).  Works with pytest too (DENSEUAV_ROOT env var for the data tests).
"""
from __future__ import print_function

import argparse
import math
import os
import sys
import tempfile
import time
import traceback

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.Head.SingleBranch import SingleBranch  # noqa: E402
from models.Head.RadialDecayRingHead import RadialDecayRingHead  # noqa: E402
from datasets.geo_utils import (haversine_m, pairwise_haversine_torch, latlog2meter, build_geo_meta,  # noqa: E402
                                parse_gps_file, build_neighbors)
from datasets.geo_sampler import GeoNeighborBatchSampler  # noqa: E402

DATA_ROOT = os.environ.get('DENSEUAV_ROOT', '')
FAST = False


def ns(**kw):
    d = dict(in_planes=768, nclasses=50, droprate=0.5, num_bottleneck=512, h=224, w=224,
             head_pool='global', block=2, num_prefix_tokens=1, patch_grid=(14, 14))
    d.update(kw)
    return argparse.Namespace(**d)


# ----------------------------------------------------------------------------- head
def test_rdr_head_shapes_and_gradients():
    torch.manual_seed(0)
    head = RadialDecayRingHead(ns(block=2))
    head.train()
    x = torch.randn(4, 197, 768, requires_grad=True)
    cls_list, feat_list = head(x)
    assert len(cls_list) == 3 and len(feat_list) == 3
    loss = sum(torch.nn.functional.cross_entropy(c, torch.arange(4)) for c in cls_list)
    loss = loss + sum(f.pow(2).mean() for f in feat_list)
    loss.backward()
    for name in ('centres', 'log_width', 'log_decay'):
        p = dict(head.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    head.eval()
    with torch.no_grad():
        _, stacked = head(x)
    assert stacked.shape == (4, 512, 3), stacked.shape


# ----------------------------------------------------------------------------- geo
def test_haversine_matches_evaluator():
    # 0.001 deg latitude at the DenseUAV site
    lat, lon = 30.3241, 120.3876
    d1 = float(haversine_m(lat, lon, lat + 0.001, lon))
    d2 = latlog2meter(lat, lon, lat + 0.001, lon)
    assert abs(d1 - d2) < 1e-6, (d1, d2)
    assert abs(d1 - 111.32) < 0.05, d1          # R = 6378.137 km  -> 111.32 m per 1e-3 deg
    t = pairwise_haversine_torch(torch.tensor([lat, lat + 0.001], dtype=torch.float64).deg2rad(),
                                 torch.tensor([lon, lon + 0.002], dtype=torch.float64).deg2rad())
    d3 = latlog2meter(lat, lon, lat + 0.001, lon + 0.002)
    assert abs(float(t[0, 1]) - d3) < 1e-6 and float(t[0, 0]) == 0.0


# ----------------------------------------------------------------------------- geo
def _line_coords(n, spacing_m=20.0, lat0=30.3, lon0=120.3):
    dlat = spacing_m / 111319.49  # metres -> degrees latitude (R=6378137)
    return np.array([[lat0 + i * dlat, lon0] for i in range(n)])


def test_neighbors_and_sampler_synthetic():
    # 12 x 12 grid, 20 m spacing
    pts = []
    for r in range(12):
        for c in range(12):
            pts.append([30.3 + r * 20 / 111319.49, 120.3 + c * 20 / (111319.49 * math.cos(math.radians(30.3)))])
    ll = np.array(pts)
    nb, nd, nn_dist, n_dup = build_neighbors(ll, np.ones(len(ll), bool), 60.0, 1.0)
    assert n_dup == 0 and abs(np.nanmedian(nn_dist) - 20) < 0.5
    assert all(len(x) > 0 for x in nb) and all((d <= 60).all() and (d > 1).all() for d in nd)
    for B in (4, 6, 16):
        s = GeoNeighborBatchSampler(len(ll), nb, batch_size=B, neighbor_dists=nd, seed=3)
        batches, st = s.plan_epoch(0)
        assert len(batches) == len(ll) // B
        for b in batches:
            assert len(b) == B and len(set(b)) == B
            # at least n_groups pairs within radius
            pairs = sum(1 for i in range(B) for j in range(i + 1, B)
                        if haversine_m(ll[b[i], 0], ll[b[i], 1], ll[b[j], 0], ll[b[j], 1]) <= 60.0)
            assert pairs >= s.n_groups, (pairs, s.n_groups)
        assert st['coverage'] > 0.95, st
        b2, _ = s.plan_epoch(0)
        assert b2 == batches  # deterministic
        b3, _ = s.plan_epoch(1)
        assert b3 != batches
        flat = list(iter(s))
        assert len(flat) == len(s)


# ------------------------------------------------------------------- real data
def test_real_gps_and_neighbours():
    if not DATA_ROOT:
        print('    (skipped: no --data_root)')
        return
    train_gps = os.path.join(DATA_ROOT, 'Dense_GPS_train.txt')
    all_gps = os.path.join(DATA_ROOT, 'Dense_GPS_ALL.txt')
    entries, stats = parse_gps_file(train_gps, split='train')
    sat_dir = os.path.join(DATA_ROOT, 'train', 'satellite')
    classes = sorted(os.listdir(sat_dir)) if os.path.isdir(sat_dir) else sorted(entries)
    meta = build_geo_meta(train_gps, classes, radius_m=60, min_dist_m=1, log=None)
    r = meta.report
    print('    real train GPS: classes {} with GPS {} | neighbours/class {} | NN median {:.2f} m | '
          'pairs {}'.format(r['n_classes_dataset'], r['n_classes_with_gps'], r['neighbors_per_class'],
                            r['nn_dist_m']['median'], r['n_unique_neighbor_pairs']))
    assert r['n_classes_with_gps'] == len(classes)
    assert r['n_lines_ignored_other_split'] == 0 and r['n_lines_bad'] == 0
    assert r['max_intra_class_coord_dev_m'] < 1.0
    assert r['n_duplicate_location_pairs'] == 0
    if len(classes) == 2256:
        assert 15 < r['neighbors_per_class']['mean'] < 30 and r['neighbors_per_class']['min'] >= 1
        assert 18 < r['nn_dist_m']['median'] < 22
    # ALL file: test lines are ignored, train coordinates identical
    meta2 = build_geo_meta(all_gps, classes, radius_m=60, min_dist_m=1, log=None)
    assert meta2.report['n_lines_ignored_other_split'] > 0
    assert np.allclose(meta.latlon, meta2.latlon)
    # E/N parsing: longitude ~120 E, latitude ~30 N
    assert 119 < np.nanmean(meta.latlon[:, 1]) < 121 and 29 < np.nanmean(meta.latlon[:, 0]) < 31
    # sampler on the real neighbourhoods
    for B in ((4, 16) if not FAST else (16,)):
        s = GeoNeighborBatchSampler(len(classes), meta.neighbors, batch_size=B,
                                    neighbor_dists=meta.neighbor_dists, seed=666)
        t0 = time.time()
        batches, st = s.plan_epoch(0)
        ll = meta.latlon
        min_pairs, tot = 10 ** 9, 0
        for b in batches:
            assert len(set(b)) == B
            D = haversine_m(ll[b, 0][:, None], ll[b, 1][:, None], ll[b, 0][None], ll[b, 1][None])
            p = int(((D > 1) & (D <= 60)).sum() // 2)
            min_pairs, tot = min(min_pairs, p), tot + p
        print('    sampler B={}: {} batches in {:.2f}s, groups/batch {}, pairs/batch mean {:.2f} min {}, '
              'coverage {:.3f}, reused {}'.format(B, len(batches), time.time() - t0, s.n_groups,
                                                tot / len(batches), min_pairs, st['coverage'], st['reused']))
        assert len(batches) == len(classes) // B
        assert min_pairs >= s.n_groups
        # original random sampler for comparison
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(classes))
        rand_pairs = []
        for i in range(0, len(perm) - B + 1, B):
            b = perm[i:i + B]
            D = haversine_m(ll[b, 0][:, None], ll[b, 1][:, None], ll[b, 0][None], ll[b, 1][None])
            rand_pairs.append(int(((D > 1) & (D <= 60)).sum() // 2))
        print('    random sampler B={}: pairs/batch mean {:.2f}, batches with 0 pairs {:.1f}%'.format(
            B, np.mean(rand_pairs), 100 * np.mean(np.array(rand_pairs) == 0)))


# ------------------------------------------------------------- loss integration
def test_loss_integration():
    from losses.loss import Loss
    from losses.registry import build_training_loss
    from datasets.geo_utils import GeoMeta
    coords = _line_coords(8)
    meta = GeoMeta([str(i) for i in range(8)], coords, np.ones(8, bool), None, None, 60, 1, {})
    base = dict(cls_loss='CELoss', feature_loss='WeightedSoftTripletLoss', kl_loss='KLLoss', nclasses=8,
                batchsize=4, sample_num=1)
    torch.manual_seed(0)
    cls1, cls2 = torch.randn(4, 8), torch.randn(4, 8)
    f1, f2 = torch.randn(4, 512, requires_grad=True), torch.randn(4, 512, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 5])
    orig = Loss(argparse.Namespace(**base))
    l0 = orig([cls1, f1], [cls2, f2], labels, labels)
    assert isinstance(l0, tuple) and len(l0) == 4
    d0 = orig([cls1, f1], [cls2, f2], labels, labels, return_dict=True)
    assert torch.allclose(d0['loss'], l0[0]) and not d0['cont_in_loss']
    loss_cfg = {
        'cross_entropy': {'enabled': True, 'weight': 1.0, 'type': 'CELoss'},
        'weighted_triplet': {'enabled': True, 'weight': 1.0, 'alpha': 3.0},
        'mutual_kl': {'enabled': True, 'weight': 1.0, 'mode': 'legacy_implementation'},
        'continuous': {'enabled': True, 'weight': 0.1, 'variant': 'main', 'alpha': 0.01, 'radius': 60.0},
    }
    mgr = build_training_loss(argparse.Namespace(loss_cfg=loss_cfg, head='SingleBranch', **base), geo_meta=meta)
    d1 = mgr([cls1, f1], [cls2, f2], labels, labels, return_dict=True)
    assert d1['cont_in_loss'] and torch.allclose(d1['loss'], d1['loss_original'] + 0.1 * d1['cont_loss'])
    d1['loss'].backward()
    assert torch.isfinite(f1.grad).all()


# ------------------------------------------------------- model / checkpoints
def _model_opt(backbone='ViTS-224', head='RadialDecayRingHead', **kw):
    d = dict(backbone=backbone, head=head, head_pool='global', h=224, w=224, nclasses=30, droprate=0.5,
             num_bottleneck=512, block=2, load_from='', backbone_pretrained=0, backbone_weights='',
             checkpoint='')
    d.update(kw)
    return argparse.Namespace(**d)


def test_model_checkpoint_roundtrip_and_load_network():
    from models.taskflow import make_model
    from tool.utils import save_checkpoint, load_network
    torch.manual_seed(0)
    opt = _model_opt()
    m = make_model(opt).eval()
    assert opt.num_prefix_tokens == 1 and opt.patch_grid == [14, 14] and opt.in_planes == 384
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        ref = m(None, x)[1][1]
    assert ref.shape == (2, 512, 3)
    with tempfile.TemporaryDirectory() as d:
        p_new = os.path.join(d, 'last.pth')
        save_checkpoint(p_new, m, 3, opt)
        p_old = os.path.join(d, 'net_119.pth')
        torch.save(m.state_dict(), p_old)  # original raw format
        for p in (p_new, p_old):
            opt2 = _model_opt(checkpoint=p, backbone_pretrained=1)
            m2 = load_network(opt2).eval()
            assert opt2.backbone_pretrained == 1  # restored after loading
            with torch.no_grad():
                out = m2(None, x)[1][1]
            assert torch.allclose(out, ref, atol=1e-5), float((out - ref).abs().max())


def test_load_from_refuses_vits_into_vitb():
    if FAST:
        print('    (skipped in --fast)')
        return
    from models.taskflow import make_model
    torch.manual_seed(0)
    small = make_model(_model_opt('ViTS-224', 'SingleBranch', block=1))
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'vits.pth')
        torch.save(small.state_dict(), p)
        try:
            make_model(_model_opt('ViTB-224', 'SingleBranch', block=1, load_from=p))
            raise AssertionError('ViT-S checkpoint must not be loaded into ViT-B')
        except ValueError as e:
            assert '384' in str(e) and '768' in str(e)
        # same backbone, different head: backbone loads, head partially, report is produced
        m = make_model(_model_opt('ViTS-224', 'RadialDecayRingHead', load_from=p))
        rep = m.load_report
        assert rep['loaded_backbone'] == rep['backbone_total'], rep
        assert rep['missing_in_ckpt'] > 0  # new RDR parameters keep their init
        print('    load report (ViT-S SingleBranch -> ViT-S RDR): {}'.format(
            {k: rep[k] for k in ('loaded', 'loaded_backbone', 'backbone_total', 'shape_mismatch', 'missing_in_ckpt')}))


TESTS = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]


def main():
    global DATA_ROOT, FAST
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default=DATA_ROOT)
    ap.add_argument('--fast', action='store_true')
    a = ap.parse_args()
    DATA_ROOT, FAST = a.data_root, a.fast
    failed = 0
    for t in TESTS:
        t0 = time.time()
        try:
            t()
            print('PASS {} ({:.1f}s)'.format(t.__name__, time.time() - t0))
        except Exception:
            failed += 1
            print('FAIL {}'.format(t.__name__))
            traceback.print_exc()
    print('{} / {} tests passed'.format(len(TESTS) - failed, len(TESTS)))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
