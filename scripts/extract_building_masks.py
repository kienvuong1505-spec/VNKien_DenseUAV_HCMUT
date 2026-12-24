# -*- coding: utf-8 -*-
"""Stage 1 of the geometry branch: building masks, computed ONCE and cached.

    python scripts/extract_building_masks.py --data_root <DenseUAV> --split test \
        --config configs/vit_lebesgue_hybrid.yaml --out cache/masks/<name>

Output: <out>/<view>/masks_XXXX.npz + meta.json, one cache per view (query_drone,
gallery_satellite, drone, satellite) so that the two domains can be inspected separately.
Per image: binary mask (bit-packed), soft probability (uint8, segmentation.soft_size), variance of
Laplacian, segmentation confidence.

* resumable: finished shards are skipped; ``--max_seconds`` stops cleanly.
* only image PATHS are read -- no label, no GPS.
* ``segmentation.backend: heuristic`` needs only numpy + opencv (no torch) and is NOT a validated
  building segmenter; the cache is stamped ``validated: false``.
"""
from __future__ import print_function

import argparse
import hashlib
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tool.config import load_config, add_config_args  # noqa: E402
from models.geometry.pipeline import (MaskCache, standard_view, read_image, geometry_config)  # noqa: E402
from models.geometry.quality import laplacian_variance  # noqa: E402
from models.geometry.building_segmentation import heuristic_builtup_probability  # noqa: E402

VIEWS = {'test': ['query_drone', 'gallery_satellite'], 'train': ['drone', 'satellite']}
EXT = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp')


def list_images(data_root, split, view):
    base = os.path.join(data_root, split, view)
    if not os.path.isdir(base):
        raise FileNotFoundError("missing folder {}".format(base))
    items = []
    for cls in sorted(os.listdir(base)):
        d = os.path.join(base, cls)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith(EXT):
                items.append(('{}/{}/{}'.format(view, cls, fn), os.path.join(d, fn)))
    return items


def _prep(path, seg_size, mask_size, view):
    hint = 4 if seg_size <= 256 else (2 if seg_size <= 512 else None)
    img = read_image(path, reduce_hint=hint)
    seg_view = standard_view(img, seg_size, view)
    mask_view = seg_view if seg_size == mask_size else standard_view(seg_view, mask_size, 'full')
    return seg_view, laplacian_variance(mask_view)


def _heuristic_worker(args):
    import cv2
    cv2.setNumThreads(1)
    key, path, seg_size, mask_size, view, thr, hcfg, soft_size = args
    try:
        seg_view, lap = _prep(path, seg_size, mask_size, view)
        prob = heuristic_builtup_probability(seg_view, **hcfg)
        if prob.shape[0] != mask_size:
            prob = cv2.resize(prob, (mask_size, mask_size), interpolation=cv2.INTER_AREA)
        soft = cv2.resize(prob, (soft_size, soft_size), interpolation=cv2.INTER_AREA)
        return key, (prob >= thr).astype(np.uint8), np.round(soft * 255).astype(np.uint8), lap, \
            float(np.abs(2 * prob - 1).mean()), None
    except Exception as e:  # keep going, report at the end
        return key, None, None, 0.0, 0.0, repr(e)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument('--data_root', required=True, help='DenseUAV root (contains train/ and test/)')
    ap.add_argument('--split', default='test', choices=['test', 'train'])
    ap.add_argument('--views', default='', help='comma list, default: all views of the split')
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard_size', default=500, type=int)
    ap.add_argument('--workers', default=2, type=int)
    ap.add_argument('--batch_size', default=8, type=int, help='torch backends')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--limit', default=0, type=int, help='debug: only the first N images of every view')
    ap.add_argument('--max_seconds', default=0, type=float, help='stop cleanly after this many seconds (resume later)')
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    g = geometry_config(cfg.get('geometry'))
    seg = dict(cfg.get('segmentation') or {})
    backend = seg.get('backend', 'hf_segformer')
    mask_size = int(g['mask_size'])
    seg_size = int(seg.get('input_size') or (mask_size if backend == 'heuristic' else 512))
    thr = float(seg.get('threshold', g['threshold']))
    soft_size = int(seg.get('soft_size') or mask_size // 2)      # resolution of the cached soft probability
    views = [v for v in args.views.split(',') if v] or VIEWS[args.split]
    t_start = time.time()

    segmenter, device = None, 'cpu'
    if backend != 'heuristic':
        import torch
        from models.geometry.building_segmentation import BuildingSegmenter
        device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
        segmenter = BuildingSegmenter.from_config(seg).to(device).eval()
        seg_info = dict(segmenter.info)
    else:
        seg_info = dict(backend='heuristic', validated=False, params=dict(seg.get('heuristic') or {}),
                        note='classical colour heuristic - NOT a validated building segmenter')

    summary = {}
    for view in views:
        items = list_images(args.data_root, args.split, view)
        if args.limit:
            items = items[:args.limit]
        cache = MaskCache(os.path.join(args.out, view))
        digest = hashlib.sha1('\n'.join(k for k, _ in items).encode('utf-8')).hexdigest()
        if os.path.isfile(cache.meta_path()):
            old = cache.read_meta()
            if old.get('keys_sha1') != digest or old.get('segmenter', {}).get('backend') != seg_info.get('backend') or \
                    old.get('mask_size') != mask_size:
                raise SystemExit("cache {} was built with another image list / segmenter / size; "
                                 "use a new --out".format(cache.directory))
        cache.write_meta(dict(view=view, split=args.split, n_images=len(items), keys_sha1=digest,
                              mask_size=mask_size, seg_input_size=seg_size, input_view=g['input_view'],
                              threshold=thr, soft_size=soft_size, shard_size=args.shard_size, segmenter=seg_info,
                              created=time.strftime('%Y-%m-%d %H:%M:%S')))
        n_shards = (len(items) + args.shard_size - 1) // args.shard_size
        errors, done_now = [], 0
        pool = None
        if segmenter is None and args.workers > 1:
            import multiprocessing as mp
            pool = mp.Pool(args.workers)
        for si in range(n_shards):
            if os.path.isfile(cache.shard_path(si)):
                continue
            if args.max_seconds and time.time() - t_start > args.max_seconds:
                break
            chunk = items[si * args.shard_size:(si + 1) * args.shard_size]
            if segmenter is None:
                jobs = [(k, p, seg_size, mask_size, g['input_view'], thr, dict(seg.get('heuristic') or {}), soft_size)
                        for k, p in chunk]
                res = pool.map(_heuristic_worker, jobs, chunksize=16) if pool else [_heuristic_worker(j) for j in jobs]
            else:
                res = _run_torch(segmenter, device, chunk, seg_size, mask_size, g['input_view'], thr, args.batch_size, soft_size)
            keys, bins, softs, laps, confs = [], [], [], [], []
            for key, b, s, lap, conf, err in res:
                if err is not None:
                    errors.append((key, err))
                    b = np.zeros((mask_size, mask_size), dtype=np.uint8)
                    s = np.zeros((soft_size, soft_size), dtype=np.uint8)
                keys.append(key)
                bins.append(b)
                softs.append(s)
                laps.append(lap)
                confs.append(conf)
            cache.write_shard(si, keys, np.stack(bins), np.stack(softs), laps, confs)
            done_now += len(chunk)
            print('[{}] shard {}/{} done ({} images this run, {:.0f}s)'.format(
                view, si + 1, n_shards, done_now, time.time() - t_start), flush=True)
        if pool:
            pool.close()
            pool.join()
        n_have = len(cache.done_shards())
        summary[view] = dict(images=len(items), shards_done=n_have, shards_total=n_shards, errors=len(errors),
                             complete=n_have == n_shards)
        for k, e in errors[:5]:
            print('  ERROR {}: {}'.format(k, e))
    print('SUMMARY', summary, 'elapsed %.0fs' % (time.time() - t_start))
    return summary


def _run_torch(segmenter, device, chunk, seg_size, mask_size, view, thr, batch_size, soft_size):
    import cv2
    import torch
    out = []
    for b0 in range(0, len(chunk), batch_size):
        part = chunk[b0:b0 + batch_size]
        imgs, laps, bad = [], [], []
        for key, path in part:
            try:
                seg_view, lap = _prep(path, seg_size, mask_size, view)
                imgs.append(torch.from_numpy(np.ascontiguousarray(seg_view[:, :, ::-1])).permute(2, 0, 1).float() / 255.0)
                laps.append(lap)
                bad.append(None)
            except Exception as e:
                imgs.append(torch.zeros(3, seg_size, seg_size))
                laps.append(0.0)
                bad.append(repr(e))
        res = segmenter(torch.stack(imgs, 0).to(device))
        prob = res['building_probability'][:, 0].float().cpu().numpy()
        for i, (key, _) in enumerate(part):
            if bad[i] is not None:
                out.append((key, None, None, 0.0, 0.0, bad[i]))
                continue
            p = prob[i]
            if p.shape[0] != mask_size:
                p = cv2.resize(p, (mask_size, mask_size), interpolation=cv2.INTER_AREA)
            soft = cv2.resize(p, (soft_size, soft_size), interpolation=cv2.INTER_AREA)
            out.append((key, (p >= thr).astype(np.uint8), np.round(soft * 255).astype(np.uint8), laps[i],
                        float(np.abs(2 * p - 1).mean()), None))
    return out


if __name__ == '__main__':
    main()
