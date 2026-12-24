# -*- coding: utf-8 -*-
"""Đo tỷ lệ mét/pixel (GSD) của DenseUAV và thử segmenter ở nhiều kích thước ảnh đầu vào.

Đổi segmentation.input_size là đổi số pixel cho CÙNG một vùng đất, tức đổi m/pixel.

Ví dụ:
    python scripts/check_mask_scale.py --data_root <DenseUAV> \
        --gps <DenseUAV>/Dense_GPS_ALL.txt --config configs/vit_lebesgue_segformer.yaml \
        --classes 002838,002256,002300,002450,002644 --sizes 256,384,512 --out results/mask_scale

Kết quả trong --out:
    gsd.json                  m/pixel ước lượng của ảnh vệ tinh (từ độ dịch giữa 2 vị trí kề nhau)
    mask_scale_<cls>.png      mỗi lớp: hàng UAV + hàng vệ tinh, mỗi cột một input_size
    summary.json / bảng in ra tỷ lệ mái nhà và độ chênh UAV-vệ tinh theo từng input_size
"""
from __future__ import division, print_function

import argparse
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from tool.config import load_config, add_config_args  # noqa: E402
from models.geometry.pipeline import standard_view, read_image  # noqa: E402
from tool.retrieval_metrics import parse_gps_file  # noqa: E402


def dist_m(a, b):
    lon1, lat1, lon2, lat2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6378137.0 * math.asin(math.sqrt(h))


def find_img(data_root, view, cls, height):
    d = os.path.join(data_root, 'test', view, cls)
    if not os.path.isdir(d):
        return None
    for fn in sorted(os.listdir(d)):
        stem = os.path.splitext(fn)[0]
        if stem == height:
            return os.path.join(d, fn)
    return None


def estimate_gsd(data_root, gps, classes, height, n_pairs=20):
    """m/pixel của ảnh vệ tinh (độ phân giải gốc) = khoảng cách GPS / độ dịch pixel (phase correlation)."""
    test_cls = sorted(c for c in os.listdir(os.path.join(data_root, 'test', 'gallery_satellite')) if c in gps)
    pairs, out = [], []
    rest = [c for c in test_cls if c not in classes]
    np.random.RandomState(0).shuffle(rest)
    cand = [c for c in classes if c in gps] + rest      # các lớp đã chọn trước, thêm lớp ngẫu nhiên cho đủ cặp
    for c in cand:
        best = min(((dist_m(gps[c], gps[o]), o) for o in test_cls if o != c), default=None)
        if best and 10.0 <= best[0] <= 40.0:
            pairs.append((c, best[1], best[0]))
        if len(pairs) >= n_pairs:
            break
    for c, o, dm in pairs:
        pa, pb = find_img(data_root, 'gallery_satellite', c, height), find_img(data_root, 'gallery_satellite', o, height)
        if not pa or not pb:
            continue
        a = cv2.cvtColor(read_image(pa), cv2.COLOR_BGR2GRAY).astype(np.float32)
        b = cv2.cvtColor(read_image(pb), cv2.COLOR_BGR2GRAY).astype(np.float32)
        s = min(a.shape[0], a.shape[1], b.shape[0], b.shape[1])
        a, b = a[:s, :s], b[:s, :s]
        win = cv2.createHanningWindow((s, s), cv2.CV_32F)
        (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
        shift = math.hypot(dx, dy)
        if resp < 0.05 or shift < 2:
            continue
        out.append(dict(a=c, b=o, dist_m=dm, shift_px=shift, response=resp, m_per_px=dm / shift, size=s))
    if not out:
        return dict(pairs=[], m_per_px_native=None, native_size=None)
    mpp = float(np.median([r['m_per_px'] for r in out]))
    size = int(np.median([r['size'] for r in out]))
    return dict(pairs=out, m_per_px_native=mpp, native_size=size,
                ground_width_m=mpp * size)


def overlay(rgb, prob):
    m = prob >= 0.5
    o = rgb.astype(np.float32).copy()
    o[m] = 0.45 * o[m] + 0.55 * np.array([255, 80, 40], np.float32)
    return o.astype(np.uint8)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--gps', default='')
    ap.add_argument('--classes', default='002838,002256,002300,002450,002644')
    ap.add_argument('--height', default='H90')
    ap.add_argument('--sizes', default='192,256,384,512')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    classes = [c.strip().zfill(6) for c in args.classes.split(',') if c.strip()]
    sizes = [int(s) for s in args.sizes.split(',')]

    # 1) m/pixel
    gsd = {}
    if args.gps:
        gsd = estimate_gsd(args.data_root, parse_gps_file(args.gps), classes, args.height)
        json.dump(gsd, open(os.path.join(args.out, 'gsd.json'), 'w'), indent=1)
        if gsd.get('m_per_px_native'):
            print('Ảnh vệ tinh {}: ~{:.3f} m/pixel ở {} px gốc -> vùng đất rộng ~{:.0f} m'.format(
                args.height, gsd['m_per_px_native'], gsd['native_size'], gsd['ground_width_m']))
            for s in sizes:
                print('   input_size {:4d} -> {:.2f} m/pixel'.format(s, gsd['ground_width_m'] / s))
        else:
            print('Không ước lượng được m/pixel (thiếu cặp vị trí kề 10-40 m hoặc phase correlation yếu).')

    # 2) chạy segmenter ở nhiều input_size
    import torch
    from models.geometry.building_segmentation import BuildingSegmenter
    cfg = load_config(args.config, args.overrides)
    seg_cfg = dict(cfg.get('segmentation') or {})
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    seg = BuildingSegmenter.from_config(seg_cfg).to(device).eval()
    view = (cfg.get('geometry') or {}).get('input_view', 'center_square')
    summary = {}
    for cls in classes:
        paths = dict(UAV=find_img(args.data_root, 'query_drone', cls, args.height),
                     SAT=find_img(args.data_root, 'gallery_satellite', cls, args.height))
        if not all(paths.values()):
            print('Bỏ qua {}: thiếu ảnh {}'.format(cls, paths))
            continue
        fig, axs = plt.subplots(2, 1 + len(sizes), figsize=(2.6 * (1 + len(sizes)), 6.3))
        summary[cls] = {}
        for r, (lab, p) in enumerate(paths.items()):
            img = read_image(p)
            rgb256 = standard_view(img, 256, view)[:, :, ::-1]
            axs[r, 0].imshow(rgb256)
            axs[r, 0].set_title('{} {}'.format(lab, cls), fontsize=9)
            for c, s in enumerate(sizes, start=1):
                v = standard_view(img, s, view)[:, :, ::-1].astype(np.float32) / 255.0
                x = torch.from_numpy(np.ascontiguousarray(v)).permute(2, 0, 1)[None].to(device)
                seg.input_size = s
                prob = seg(x)['building_probability'][0, 0].float().cpu().numpy()
                prob256 = cv2.resize(prob, (256, 256), interpolation=cv2.INTER_AREA)
                ratio = float((prob256 >= 0.5).mean())
                summary[cls].setdefault(str(s), {})[lab] = ratio
                axs[r, c].imshow(overlay(rgb256, prob256))
                mpp = (' | {:.2f} m/px'.format(gsd['ground_width_m'] / s) if gsd.get('ground_width_m') else '')
                axs[r, c].set_title('input {}{}\nmái {:.1f}%'.format(s, mpp, 100 * ratio), fontsize=8.5)
        for a in axs.ravel():
            a.set_xticks([])
            a.set_yticks([])
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, 'mask_scale_{}.png'.format(cls)), dpi=150)
        plt.close(fig)

    print('\n| input_size | ' + ' | '.join('{} UAV/SAT'.format(c) for c in summary) + ' |')
    for s in sizes:
        cells = []
        for c in summary:
            r = summary[c].get(str(s), {})
            cells.append('{:.1f}/{:.1f}%'.format(100 * r.get('UAV', 0), 100 * r.get('SAT', 0)))
        print('| {} | {} |'.format(s, ' | '.join(cells)))
    json.dump(dict(gsd=gsd, building_ratio=summary), open(os.path.join(args.out, 'summary.json'), 'w'), indent=1)
    print('\nXem các hình mask_scale_*.png trong', args.out)


if __name__ == '__main__':
    main()
