# -*- coding: utf-8 -*-
"""Measure what one NEW UAV image costs online, stage by stage, on real DenseUAV test images.

Every number of the latency tables of the report comes from the JSON written here; nothing is typed
in by hand.  Run it alone (no other CPU/GPU job), from the DenseUAV_unified root:

    python report/scripts/measure_online_latency.py --data_root <DenseUAV> --part online
    python report/scripts/measure_online_latency.py --data_root <DenseUAV> --part variants

online    ViT forward (image + mirrored image, as test.py does), cosine + Top-20, SegFormer (GPU / CPU), polygons + 5 corners + Lebesgue,
          consistent-voting re-ranking, and the gate that decides whether the last three run.
          The descriptors computed online are compared with the offline cache as a sanity check.
variants  matching time (ms/query) of every configuration of the ablation table.
"""
from __future__ import division, print_function

import argparse
import json
import os
import sys
import time
from collections import OrderedDict

os.environ.setdefault('HF_HUB_OFFLINE', '1')            # weights are read from the local cache

import numpy as np
import torch
from PIL import Image

# Windows consoles default to a legacy code page that cannot print Vietnamese paths
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8')

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tool.config import load_config  # noqa: E402
from tool.retrieval_metrics import load_vit_features  # noqa: E402
from tool.visual.heatmap import load_unified_model, build_eval_transform  # noqa: E402
from models.geometry.building_segmentation import BuildingSegmenter  # noqa: E402
from models.geometry.geometric_matching import GeometryMatcher  # noqa: E402
from models.geometry.lebesgue_descriptor import raster_fine_histogram_torch  # noqa: E402
from models.geometry.pipeline import (GeometryFeatures, analyse_mask, geometry_config,  # noqa: E402
                                      read_image, soft_to_size, standard_view)
from models.geometry.quality import DEFAULTS as QUALITY_DEFAULTS, laplacian_variance  # noqa: E402
from models.hybrid.confidence_fusion import effective_alpha, margin_gate_weight, pair_confidence  # noqa: E402
from models.hybrid.hybrid_similarity import l2_normalize, rerank_topk, topk_indices, vit_similarity  # noqa: E402
from scripts.evaluate_hybrid import align_dataset, hybrid_config  # noqa: E402

VARIANTS = OrderedDict([
    ('default', {}),
    ('rot:none', dict(rotation_mode='none', rotation_search=False)),
    ('rot:interpolated', dict(rotation_mode='interpolated', rotation_upsample=4)),
    ('w:uniform', dict(weight_function='uniform')),
    ('w:exponential', dict(weight_function='exponential')),
    ('grid:3x16', dict(num_sectors=16)),
    ('grid:4x16', dict(num_rings=4, num_sectors=16)),
    ('norm:cell_average', dict(normalization='cell_average')),
    ('norm:l2', dict(normalization='l2')),
    ('scale:single', dict(scale_search=False)),
])


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def stats(ms):
    a = np.asarray(ms, dtype=np.float64)
    return OrderedDict(n=int(a.size), mean=round(float(a.mean()), 2), std=round(float(a.std(ddof=1)), 2),
                       median=round(float(np.median(a)), 2), p10=round(float(np.percentile(a, 10)), 2),
                       p90=round(float(np.percentile(a, 90)), 2))


def matcher_for(q_feats, g_feats, g_cfg):
    keys = ('num_rings', 'num_sectors', 'weight_function', 'normalization', 'anchor_mode', 'rotation_mode',
            'rotation_search', 'rotation_upsample', 'min_valid_cell', 'position_sigma', 'scale_search', 'multi_agg')
    return GeometryMatcher(q_feats, g_feats, **{k: g_cfg[k] for k in keys})


class OnlineSystem(object):
    """The deployed pipeline: gallery side pre-computed, query side computed from the raw image."""

    def __init__(self, args, cfg):
        self.g_cfg = geometry_config(cfg.get('geometry'))
        self.h_cfg = hybrid_config(cfg.get('hybrid'))
        self.q_cfg = dict(QUALITY_DEFAULTS)
        self.q_cfg.update(cfg.get('quality') or {})
        self.seg_cfg = dict(cfg.get('segmentation') or {})
        self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        vit = load_vit_features(args.features)
        q = GeometryFeatures.load(os.path.join(args.geom_cache, 'query_drone.npz'))
        g = GeometryFeatures.load(os.path.join(args.geom_cache, 'gallery_satellite.npz'))
        self.vit, self.q, self.g = align_dataset(vit, q, g)
        self.gallery = l2_normalize(self.vit['gallery_f'])
        self.matcher = matcher_for(self.q, self.g, self.g_cfg)
        self.model, self.opt, _ = load_unified_model(args.model_config, args.checkpoint, device=self.dev)
        self.tf = build_eval_transform(self.opt.h, self.opt.w)
        self.seg = BuildingSegmenter.from_config(self.seg_cfg).to(self.dev).eval()

    @torch.no_grad()
    def embed(self, pil):
        x = self.tf(pil).unsqueeze(0)
        x = torch.cat([x, torch.flip(x, dims=(3,))], 0).to(self.dev)      # image + mirrored image, as in test.py
        f = self.model(x, None)[0][1].float().sum(dim=0, keepdim=True)
        if f.dim() == 3:
            f = f / torch.norm(f, p=2, dim=1, keepdim=True)
        f = f.reshape(1, -1).cpu().numpy()
        return l2_normalize(f)[0]

    def retrieve(self, z):
        sim = (self.gallery @ z)[None]
        tk = topk_indices(sim, int(self.h_cfg['top_k']))
        s = np.take_along_axis(sim, tk, axis=1)
        return tk, s, bool(margin_gate_weight(s, self.h_cfg['margin_tau'], self.h_cfg['margin_rank_gap'])[0] > 0)

    @torch.no_grad()
    def segment(self, bgr, seg=None, dev=None):
        seg, dev = seg or self.seg, dev or self.dev
        import cv2
        size, S = int(self.seg_cfg['input_size']), int(self.g_cfg['mask_size'])
        view = standard_view(bgr, size, self.g_cfg['input_view'])
        x = torch.from_numpy(np.ascontiguousarray(view[:, :, ::-1])).permute(2, 0, 1).float() / 255.0
        p = seg(x.unsqueeze(0).to(dev))['building_probability'][0, 0].float().cpu().numpy()
        p = cv2.resize(p, (S, S), interpolation=cv2.INTER_AREA)
        soft = np.round(cv2.resize(p, (int(self.seg_cfg['soft_size']),) * 2, interpolation=cv2.INTER_AREA) * 255)
        return (p >= float(self.seg_cfg['threshold'])).astype(np.uint8), soft.astype(np.uint8), \
            laplacian_variance(standard_view(view, S, 'full'))

    def describe(self, binary, soft, lap):
        c, S = self.g_cfg, int(self.g_cfg['mask_size'])
        info = analyse_mask(binary, soft_to_size(soft, S), c, lap_var=lap, validated=True, quality_cfg=self.q_cfg)
        m = torch.from_numpy(info['mask'].astype(np.float32))[None]
        a = torch.from_numpy(info['anchor_xy'].astype(np.float32))[None]
        weights = (('uniform', 1.0), ('linear', 1.0), ('exponential', float(c['beta'])))
        rp = float(c['radius']) * S / 2.0                # the query descriptor only needs scale 1.0
        h, _ = raster_fine_histogram_torch(m, a, rp, c['fine_rings'], c['fine_sectors'], weights,
                                           supersample=c['supersample'], pixel_area=1.0 / (rp * rp))
        return h[0].numpy(), info

    def rerank(self, qi, tk, s_v):
        s_l = self.matcher.similarity(qi, tk[0])[0][None]
        c = pair_confidence(self.q.reliability[qi:qi + 1], np.asarray(self.g.reliability)[tk])
        return rerank_topk(s_v, s_l, tk, alpha=effective_alpha(self.h_cfg['alpha'], c),
                           calibration=self.h_cfg['calibration'])[0]


def part_online(args, cfg):
    sys_ = OnlineSystem(args, cfg)
    n_q = len(sys_.vit['query_label'])
    rng = np.random.default_rng(666)
    pick = np.sort(rng.choice(n_q, size=args.n_images, replace=False))
    paths = [os.path.join(args.data_root, 'test', *sys_.vit['query_key'][i].split('/')) for i in pick]
    ms = OrderedDict((k, []) for k in ('vit', 'cosine_top20', 'segformer', 'geometry', 'rerank'))
    cos_err, hist_err, rel_err = [], [], []
    scale1 = list(sys_.q.meta['scales']).index(1.0)

    def tick(name, fn, *a):
        sync()
        t = time.perf_counter()
        out = fn(*a)
        sync()
        ms[name].append(1000.0 * (time.perf_counter() - t))
        return out

    for warm in (True, False):
        for k in ms:
            ms[k] = []
        for qi, path in list(zip(pick, paths))[:8 if warm else None]:
            pil = Image.open(path).convert('RGB')        # full frame for the ViT, as in test.py
            bgr = read_image(path, reduce_hint=2)        # half-size decode, as in extract_building_masks.py
            z = tick('vit', sys_.embed, pil)
            tk, s_v, _ = tick('cosine_top20', sys_.retrieve, z)
            binary, soft, lap = tick('segformer', sys_.segment, bgr)
            h, info = tick('geometry', sys_.describe, binary, soft, lap)
            tick('rerank', sys_.rerank, qi, tk, s_v)
            if not warm:
                cos_err.append(1.0 - float(z @ l2_normalize(sys_.vit['query_f'][qi:qi + 1])[0]))
                ref = np.asarray(sys_.q.hist[qi][:, scale1])
                hist_err.append(float(np.abs(h.reshape(ref.shape) - ref).sum() / max(np.abs(ref).sum(), 1e-9)))
                rel_err.append(abs(info['reliability'] - float(sys_.q.reliability[qi])))

    seg_cpu = BuildingSegmenter.from_config(sys_.seg_cfg).to('cpu').eval()
    cpu_ms = []
    for i, path in enumerate(paths[:args.n_cpu + 1]):
        img = read_image(path, reduce_hint=2)
        t = time.perf_counter()
        sys_.segment(img, seg_cpu, torch.device('cpu'))
        if i:                                            # the first call warms the thread pool up
            cpu_ms.append(1000.0 * (time.perf_counter() - t))

    with torch.no_grad():                                # throughput at batch 16 (as used offline)
        x = torch.randn(16, 3, sys_.opt.h, sys_.opt.w, device=sys_.dev)
        b16 = []
        for i in range(12):
            sync()
            t = time.perf_counter()
            sys_.model(x, None)
            sync()
            if i >= 4:
                b16.append(1000.0 * (time.perf_counter() - t) / 16.0)

    full = []
    for qi in pick[:4]:
        t = time.perf_counter()
        sys_.matcher.similarity_matrix(np.array([qi]), np.arange(len(sys_.g)))
        full.append(1000.0 * (time.perf_counter() - t))

    st = OrderedDict((k, stats(v)) for k, v in ms.items())
    st['segformer_cpu'] = stats(cpu_ms)
    st['vit_batch16_per_image'] = stats(b16)
    st['lebesgue_full_gallery'] = stats(full[1:])

    # share of the 2,331 queries that open the gate, and the resulting expected latency
    sim = vit_similarity(sys_.vit['query_f'], sys_.vit['gallery_f'])
    s_top = np.take_along_axis(sim, topk_indices(sim, 20), axis=1)
    vis = st['vit']['mean'] + st['cosine_top20']['mean']
    tail = st['geometry']['mean'] + st['rerank']['mean']
    geo_gpu, geo_cpu = st['segformer']['mean'] + tail, st['segformer_cpu']['mean'] + tail
    scen = OrderedDict([('visual_only', vis), ('hybrid_every_frame_gpu', vis + geo_gpu),
                        ('hybrid_every_frame_segformer_cpu', vis + geo_cpu)])
    rates = OrderedDict()
    for tau in (0.05, 0.08, 0.12):
        rates['%.2f' % tau] = round(float(np.mean(margin_gate_weight(s_top, tau, 6) > 0)), 4)
        scen['hybrid_gate_tau_%.2f' % tau] = vis + rates['%.2f' % tau] * geo_gpu
    scen = OrderedDict((k, OrderedDict(ms=round(v, 2), fps=round(1000.0 / v, 1))) for k, v in scen.items())
    return OrderedDict(
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
        cpu_threads=torch.get_num_threads(), torch=torch.__version__, seed=666, n_images=int(args.n_images),
        note='real test images, batch 1; ViT in FP32, SegFormer in AMP on GPU / FP32 on CPU; '
             'file decoding excluded (a camera delivers raw frames); scenario = sum of stage means; gate scenarios are expectations over all queries',
        stages_ms=st, gate_open_rate=rates, scenarios=scen,
        sanity=OrderedDict(max_cosine_distance_to_stored_embedding=float(np.max(cos_err)),
                           median_relative_histogram_difference=float(np.median(hist_err)),
                           p90_relative_histogram_difference=float(np.percentile(hist_err, 90)),
                           median_reliability_difference=float(np.median(rel_err))))


def part_variants(args, cfg):
    g_cfg = geometry_config(cfg.get('geometry'))
    vit = load_vit_features(args.features)
    q = GeometryFeatures.load(os.path.join(args.geom_cache, 'query_drone.npz'))
    g = GeometryFeatures.load(os.path.join(args.geom_cache, 'gallery_satellite.npz'))
    vit, q, g = align_dataset(vit, q, g)
    pick = np.sort(np.random.default_rng(666).choice(len(q), size=args.n_match, replace=False))
    tk = topk_indices(l2_normalize(vit['query_f'][pick]) @ l2_normalize(vit['gallery_f']).T, 20)
    need, inv = np.unique(tk, return_inverse=True)       # only the shortlisted tiles are ever matched
    tk, g, q = inv.reshape(tk.shape), g.take(need), q.take(pick)
    out = OrderedDict()
    for name, ov in VARIANTS.items():
        m = matcher_for(q, g, dict(g_cfg, **ov))
        for i in range(10):
            m.similarity(i, tk[i])
        best = []
        for _ in range(3):                               # three passes; the median pass is reported
            t = time.perf_counter()
            for i in range(len(pick)):
                m.similarity(i, tk[i])
            best.append(1000.0 * (time.perf_counter() - t) / len(pick))
        out[name] = round(float(np.median(best)), 2)
        print('  {:20s} {:6.2f} ms/q  (passes {})'.format(name, out[name], [round(b, 2) for b in best]), flush=True)
    return OrderedDict(n_queries=int(args.n_match), top_k=20, passes=3, ms_per_query=out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_root', required=True, help='DenseUAV root (contains test/)')
    ap.add_argument('--part', required=True, choices=['online', 'variants'])
    ap.add_argument('--config', default=os.path.join(ROOT, 'configs', 'vit_lebesgue_segformer.yaml'))
    ap.add_argument('--model_config', default=os.path.join(ROOT, 'configs', 'vit_radial.yaml'))
    ap.add_argument('--checkpoint', default=os.path.join(ROOT, 'results', 'M4', 'best.pth'))
    ap.add_argument('--features', default=os.path.join(ROOT, 'results', 'M4', 'pytorch_result_1.mat'))
    ap.add_argument('--geom_cache', default=os.path.join(ROOT, 'cache', 'geometry', 'segformer_loveda_a5'))
    ap.add_argument('--n_images', default=100, type=int)
    ap.add_argument('--n_cpu', default=12, type=int)
    ap.add_argument('--n_match', default=400, type=int)
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'online_latency.json'))
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    res = part_online(args, cfg) if args.part == 'online' else part_variants(args, cfg)
    data = OrderedDict()
    if os.path.isfile(args.out):
        with open(args.out, encoding='utf-8') as f:
            data = json.load(f, object_pairs_hook=OrderedDict)
    data[args.part] = res
    payload = json.dumps(data, indent=2, ensure_ascii=False)
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write(payload)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
