# -*- coding: utf-8 -*-
"""Stage 2 of the geometry branch: extract polygons, anchors x*, and Lebesgue integrals from cached masks.

    python scripts/extract_geometry_features.py --mask_cache cache/masks/<name> \
        --config configs/vit_lebesgue_hybrid.yaml --out cache/geometry/<name>

Reads <mask_cache>/<view>/masks_XXXX.npz + meta.json and writes <out>/<view>.npz (GeometryFeatures)
plus <out>/summary.json.  Because integrals are computed on a fine grid (fine_rings x fine_sectors,
default 12x16) for all three radial weight functions (uniform, linear, exponential) and all
anchor slots (slot 0 = image_center, slot 1 = nearest_vertex, slots 1..M = multi_anchor), a single
extraction supports all downstream partition, weight-function, and anchor-mode ablations without
re-integrating pixels.
"""
from __future__ import division, print_function

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tool.config import load_config, add_config_args  # noqa: E402
from models.geometry.pipeline import MaskCache, extract_geometry_features, geometry_config  # noqa: E402
from models.geometry.quality import DEFAULTS as QUALITY_DEFAULTS  # noqa: E402


def discover_views(mask_cache_dir):
    if not os.path.isdir(mask_cache_dir):
        raise FileNotFoundError("mask_cache directory not found: {}".format(mask_cache_dir))
    views = []
    for name in sorted(os.listdir(mask_cache_dir)):
        sub = os.path.join(mask_cache_dir, name)
        if os.path.isdir(sub) and os.path.isfile(os.path.join(sub, 'meta.json')):
            views.append(name)
    return views


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument('--mask_cache', required=True, help='directory produced by scripts/extract_building_masks.py')
    ap.add_argument('--out', required=True, help='output directory for <view>.npz and summary.json')
    ap.add_argument('--views', default='', help='comma-separated views (default: all views in --mask_cache)')
    ap.add_argument('--device', default='auto', help='auto | cpu | cuda')
    ap.add_argument('--batch_size', default=64, type=int)
    ap.add_argument('--limit', default=0, type=int, help='debug: only process first N images per view')
    args = ap.parse_args(argv)

    import torch
    cfg = load_config(args.config, args.overrides)
    g_cfg = geometry_config(cfg.get('geometry'))
    q_cfg = dict(QUALITY_DEFAULTS)
    q_cfg.update(cfg.get('quality') or {})

    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    views = [v.strip() for v in args.views.split(',') if v.strip()] or discover_views(args.mask_cache)
    if not views:
        raise ValueError("no views with meta.json found under {}".format(args.mask_cache))

    os.makedirs(args.out, exist_ok=True)
    summary = dict(mask_cache=os.path.abspath(args.mask_cache), out=os.path.abspath(args.out),
                   device=str(device), geometry=g_cfg, quality=q_cfg, views={})
    t_all = time.time()

    for view in views:
        t0 = time.time()
        cache = MaskCache(os.path.join(args.mask_cache, view))
        if not os.path.isfile(cache.meta_path()):
            raise FileNotFoundError("missing meta.json in {}".format(cache.directory))
        keys_filter = None
        if args.limit and args.limit > 0:
            keys_filter = cache.keys()[:args.limit]

        def _prog(n):
            if n % 2000 == 0:
                print('[{}] processed {} images ({:.1f}s)'.format(view, n, time.time() - t0), flush=True)

        feats = extract_geometry_features(cache, cfg=g_cfg, quality_cfg=q_cfg, device=device,
                                          batch_size=args.batch_size, keys_filter=keys_filter,
                                          progress=_prog)
        out_file = os.path.join(args.out, '{}.npz'.format(view))
        feats.save(out_file)
        dt = time.time() - t0
        building_lo = float(q_cfg.get('building_lo', 0.01))
        valid_mask = (np.asarray(feats.n_polygons) >= 1) & (np.asarray(feats.building_ratio) >= building_lo)
        v_stat = dict(
            n_images=len(feats),
            file=os.path.abspath(out_file),
            validated=bool(feats.meta.get('validated', False)),
            segmenter=feats.meta.get('segmenter', {}),
            unit=feats.meta.get('unit', ''),
            anchor_fallback_rate=float(np.mean(feats.fallback)),
            valid_mask_rate=float(np.mean(valid_mask)),
            mean_reliability=float(np.mean(feats.reliability)),
            mean_building_ratio=float(np.mean(feats.building_ratio)),
            mean_seg_conf=float(np.mean(feats.seg_conf)),
            mean_entropy=float(np.mean(feats.entropy)),
            mean_n_polygons=float(np.mean(feats.n_polygons)),
            mean_n_vertices=float(np.mean(feats.n_vertices)),
            seconds=round(dt, 2),
        )
        summary['views'][view] = v_stat
        print('[{}] saved {} ({} images, valid_mask={:.1f}%, fallback={:.1f}%, rel={:.3f}, {:.1f}s)'.format(
            view, out_file, len(feats), 100.0 * v_stat['valid_mask_rate'],
            100.0 * v_stat['anchor_fallback_rate'], v_stat['mean_reliability'], dt), flush=True)

    summary['total_seconds'] = round(time.time() - t_all, 2)
    with open(os.path.join(args.out, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print('SUMMARY written to', os.path.join(args.out, 'summary.json'))
    return summary


if __name__ == '__main__':
    main()

