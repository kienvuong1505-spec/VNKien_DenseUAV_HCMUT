# -*- coding: utf-8 -*-
"""Two measurements that back (or limit) the motivation of the visual channel.

    radial      Is the ViT activation stronger at the image centre?  L2 norm of every patch token,
                averaged over four radius rings, on random test images.  M0 has no radial head, so
                its profile is not a side effect of RDR-Head.
    neighbours  Does the embedding distance follow the ground distance?  Mean distance between the
                embeddings of two satellite tiles (same crop, different test locations) per range of
                ground distance, next to the ContinuousLoss target 0.01 * d.

Usage (about 40 s with a GPU):
    python report/scripts/measure_feature_geometry.py --data_root <DenseUAV> --m0_dir <M0>

Writes results/feature_geometry.json.
"""
from __future__ import division, print_function

import argparse
import glob
import json
import os
import random
import sys
from collections import OrderedDict

import numpy as np

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tool.retrieval_metrics import (  # noqa: E402
    load_vit_features, parse_gps_file, positions_for_labels, haversine_m,
)

RING_EDGES = (0.25, 0.50, 0.75)                      # normalised radius: centre ring .. border ring
RANGES_M = ((1, 25), (25, 45), (45, 60), (60, 200), (500, float('inf')))
VIEWS = OrderedDict((('uav', 'query_drone/*/*.JPG'), ('satellite', 'gallery_satellite/*/H90.tif')))


def radial_profile(config, checkpoint, data_root, n_images, seed=0):
    import torch
    from PIL import Image
    from tool.visual.heatmap import build_eval_transform, extract_patch_heatmap, load_unified_model

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_unified_model(config, checkpoint, device=device)[0].eval()
    tf = build_eval_transform(224, 224)
    rng = random.Random(seed)
    out = OrderedDict()
    for view, pattern in VIEWS.items():
        files = sorted(glob.glob(os.path.join(data_root, 'test', pattern)))
        rows = []
        for path in rng.sample(files, n_images):
            with torch.no_grad():
                x = tf(Image.open(path).convert('RGB')).unsqueeze(0).to(device)
                h = np.asarray(extract_patch_heatmap(model, x, reduction='l2')['raw_heatmap'], dtype=np.float64)
            axis = (np.arange(h.shape[0]) + 0.5) / h.shape[0] * 2.0 - 1.0
            ring = np.digitize(np.hypot(axis[None], axis[:, None]) / np.sqrt(2.0), RING_EDGES)
            rows.append([h[ring == k].mean() / h.mean() for k in range(len(RING_EDGES) + 1)])
        rows = np.array(rows)
        out[view] = dict(n_images=len(rows), relative_l2_centre_to_border=rows.mean(axis=0).round(4).tolist(),
                         share_centre_above_border=float((rows[:, 0] > rows[:, -1]).mean()))
    return out


def neighbour_distance(mat_path, gps):
    vit = load_vit_features(mat_path)
    labels = np.asarray(vit['gallery_label'])
    ids = np.unique(vit['query_label'])                                     # the 777 test locations
    rows = np.array([np.flatnonzero(labels == i)[0] for i in ids])          # same crop for every location
    f = np.asarray(vit['gallery_f'][rows], dtype=np.float64)
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    dist = np.sqrt(np.maximum(2.0 - 2.0 * f @ f.T, 0.0))
    p = np.asarray(positions_for_labels(ids, gps), dtype=np.float64)
    ground = haversine_m(p[:, None, 0], p[:, None, 1], p[None, :, 0], p[None, :, 1])
    upper = np.triu(np.ones_like(dist, dtype=bool), 1)
    out = []
    for lo, hi in RANGES_M:
        sel = upper & (ground > lo) & (ground <= hi)
        out.append(dict(range_m=[lo, None if hi == float('inf') else hi], n_pairs=int(sel.sum()),
                        embedding_distance=float(dist[sel].mean()),
                        continuous_loss_target=float(0.01 * ground[sel].mean()) if hi <= 60 else None))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_root', default=os.environ.get('DENSEUAV_DATA_ROOT', ''), required=False)
    ap.add_argument('--m0_dir', required=True, help='folder with net_119.pth and pytorch_result_1.mat of M0')
    ap.add_argument('--m4_dir', default=os.path.join(ROOT, 'results', 'M4'))
    ap.add_argument('--n_images', type=int, default=150, help='images per view and model')
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'feature_geometry.json'))
    args = ap.parse_args(argv)
    gps = parse_gps_file(os.path.join(args.data_root, 'Dense_GPS_ALL.txt'))
    cfg = os.path.join(ROOT, 'configs')
    report = OrderedDict()
    report['radial_l2'] = OrderedDict((
        ('M0', radial_profile(os.path.join(cfg, 'denseuav_legacy.yaml'),
                              os.path.join(args.m0_dir, 'net_119.pth'), args.data_root, args.n_images)),
        ('M4', radial_profile(os.path.join(cfg, 'vit_radial.yaml'),
                              os.path.join(args.m4_dir, 'best.pth'), args.data_root, args.n_images)),
    ))
    report['neighbour_embedding_distance'] = OrderedDict(
        (name, neighbour_distance(os.path.join(folder, 'pytorch_result_1.mat'), gps))
        for name, folder in (('M0', args.m0_dir), ('M4', args.m4_dir)))
    with open(args.out, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=1, ensure_ascii=False))
    print('Saved', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
