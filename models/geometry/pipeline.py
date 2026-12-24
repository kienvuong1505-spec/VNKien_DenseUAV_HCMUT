# -*- coding: utf-8 -*-
"""Geometry pipeline: image -> building mask -> polygons -> anchors x* -> Lebesgue descriptors.

Stages and caches (each one is written once and reused):

    1. masks      scripts/extract_building_masks.py     MaskCache shards  (binary + soft + quality)
    2. geometry   scripts/extract_geometry_features.py  GeometryFeatures  (.npz, fine ring-sector grid)
    3. matching   scripts/evaluate_hybrid.py            any (rings, sectors, f, anchor, rotation)
                                                        configuration is derived from the cache

Anchor slots stored for every image:  slot 0 = image centre,  slots 1..M = reliable building
vertices sorted by distance to the centre (slot 1 = "nearest vertex").  The three anchor modes of
the ablation are therefore read from ONE cache:

    image_center    -> slot 0
    nearest_vertex  -> slot 1            (slot 0 if the image has no reliable vertex = fallback)
    multi_anchor    -> slots 1..M        (slot 0 if none)

The two views (UAV, satellite) are processed independently; nothing here sees a label or a GPS.
"""
from __future__ import division, print_function

import glob
import json
import os

import cv2
import numpy as np

from .polygon_extraction import extract_polygons, clean_binary_mask, count_vertices
from .anchor_selection import select_anchors, normalized_offsets
from .quality import mask_signals, geometry_reliability, laplacian_variance

DEFAULT_GEOMETRY = dict(
    mask_size=256,                 # side of the standardised square mask the integral is computed on
    input_view='center_square',    # center_square: crop the central square (UAV frames are 4:3) | full
    threshold=0.5,
    use_soft_mask=False,           # integrate the soft probability instead of the binary mask
    # polygon extraction
    min_area_frac=0.002, epsilon_frac=0.01, open_ksize=3, close_ksize=5,
    orthogonalize=True, chamfer_frac=0.025, ortho_snap_deg=18.0,
    # anchors
    anchor_mode='nearest_vertex', num_anchors=3, min_confidence=0.2, min_anchor_sep=0.08,
    multi_agg='conf_mean',
    vertex_filter='reliable', min_corner_deg=35.0, max_corner_deg=155.0, right_angle_sigma=45.0,
    min_edge_frac=0.02, max_center_dist=None,
    # partition / integral
    num_rings=3, num_sectors=8, fine_rings=12, fine_sectors=16,
    radius=0.6, radius_mode='normalized', radius_scales=[1.0],
    weight_function='linear', beta=1.0, normalization='raw', supersample=1,
    scale_normalization=True, gsd=None,
    # matching
    rotation_mode='circular_shift', rotation_search=True, rotation_upsample=8,
    min_valid_cell=0.5, position_sigma=0.35, scale_search=False,
)
WEIGHT_SLOTS = (('uniform', None), ('linear', None), ('exponential', 'beta'))


def geometry_config(cfg=None, **overrides):
    out = dict(DEFAULT_GEOMETRY)
    out.update({k: v for k, v in (cfg or {}).items() if v is not None or k in ('gsd', 'max_center_dist')})
    out.update(overrides)
    if out['fine_rings'] % out['num_rings'] or out['fine_sectors'] % out['num_sectors']:
        raise ValueError("fine grid {}x{} must be a multiple of {}x{}".format(
            out['fine_rings'], out['fine_sectors'], out['num_rings'], out['num_sectors']))
    return out


# --------------------------------------------------------------------------------------
# standard view
# --------------------------------------------------------------------------------------
def standard_view(img_bgr, size=256, view='center_square'):
    """The view the geometry branch works on (the ViT branch keeps its own preprocessing).

    center_square: central square crop, then resize.  The UAV frame is 1440x1080 while the satellite
    tile is square; the crop keeps the optical centre in the middle of both.  full: plain resize.
    """
    h, w = img_bgr.shape[:2]
    if view == 'center_square':
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        img_bgr = img_bgr[y0:y0 + s, x0:x0 + s]
    elif view != 'full':
        raise ValueError("input_view must be center_square | full")
    if img_bgr.shape[0] != size or img_bgr.shape[1] != size:
        interp = cv2.INTER_AREA if min(img_bgr.shape[:2]) > size else cv2.INTER_LINEAR
        img_bgr = cv2.resize(img_bgr, (size, size), interpolation=interp)
    return img_bgr


def read_image(path, reduce_hint=None):
    """BGR uint8.  ``reduce_hint`` (2/4/8) lets libjpeg decode large JPEGs at reduced size.
    Uses np.fromfile + cv2.imdecode directly on non-ASCII (e.g. Vietnamese) Windows paths."""
    flag = cv2.IMREAD_COLOR
    if reduce_hint in (2, 4, 8) and path.lower().endswith(('.jpg', '.jpeg')):
        flag = {2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}[reduce_hint]
    img = None
    if path.isascii():
        img = cv2.imread(path, flag)
    if img is None and os.path.isfile(path):
        buf = np.fromfile(path, dtype=np.uint8)
        if buf.size > 0:
            img = cv2.imdecode(buf, flag)
    if img is None:
        raise IOError("cannot read image {}".format(path))
    return img


# --------------------------------------------------------------------------------------
# mask cache
# --------------------------------------------------------------------------------------
class MaskCache(object):
    """Sharded cache: <dir>/masks_<shard>.npz + meta.json.

    per image: binary mask packed to bits [S*S/8], soft mask uint8 at S/2 (0..255), lap_var,
    seg_confidence.  ``meta.json`` records the segmenter (backend / model id / revision) and whether
    it was validated -- a cache from an unvalidated segmenter stays marked as such downstream.
    """

    def __init__(self, directory):
        self.directory = directory

    def meta_path(self):
        return os.path.join(self.directory, 'meta.json')

    def write_meta(self, meta):
        os.makedirs(self.directory, exist_ok=True)
        with open(self.meta_path(), 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    def read_meta(self):
        with open(self.meta_path(), 'r', encoding='utf-8') as f:
            return json.load(f)

    def shard_path(self, i):
        return os.path.join(self.directory, 'masks_%04d.npz' % i)

    def done_shards(self):
        return sorted(glob.glob(os.path.join(self.directory, 'masks_*.npz')))

    def write_shard(self, i, keys, binary, soft, lap_var, seg_conf):
        os.makedirs(self.directory, exist_ok=True)
        tmp = self.shard_path(i) + '.tmp.npz'
        np.savez_compressed(tmp, keys=np.asarray(keys), bits=np.packbits(np.asarray(binary, dtype=np.uint8).reshape(len(keys), -1), axis=1),
                            soft=np.asarray(soft, dtype=np.uint8), lap_var=np.asarray(lap_var, dtype=np.float32),
                            seg_conf=np.asarray(seg_conf, dtype=np.float32),
                            size=np.asarray(binary.shape[1], dtype=np.int32))
        os.replace(tmp, self.shard_path(i))

    def iter_shards(self):
        for p in self.done_shards():
            z = np.load(p, allow_pickle=False)
            S = int(z['size'])
            binary = np.unpackbits(z['bits'], axis=1)[:, :S * S].reshape(-1, S, S)
            yield dict(keys=[str(k) for k in z['keys']], binary=binary, soft=z['soft'], lap_var=z['lap_var'],
                       seg_conf=z['seg_conf'], size=S)

    def keys(self):
        out = []
        for p in self.done_shards():
            out.extend(str(k) for k in np.load(p, allow_pickle=False)['keys'])
        return out


def soft_to_size(soft_u8, size):
    p = soft_u8.astype(np.float32) / 255.0
    if p.shape[0] != size:
        p = cv2.resize(p, (size, size), interpolation=cv2.INTER_LINEAR)
    return p


# --------------------------------------------------------------------------------------
# mask -> polygons -> anchors -> quality
# --------------------------------------------------------------------------------------
def analyse_mask(binary, prob=None, cfg=None, lap_var=None, valid=None, validated=True, quality_cfg=None):
    """One image.  Returns a dict with the cleaned mask, polygons, anchor slots and quality signals."""
    c = geometry_config(cfg)
    S = binary.shape[0]
    clean = clean_binary_mask(binary, c['min_area_frac'], c['open_ksize'], c['close_ksize'])
    polys = extract_polygons(
        clean, soft=prob, min_area_frac=c['min_area_frac'], epsilon_frac=c['epsilon_frac'],
        clean=False, orthogonalize=bool(c.get('orthogonalize', True)),
        chamfer_frac=float(c.get('chamfer_frac', 0.025)),
        ortho_snap_deg=float(c.get('ortho_snap_deg', 18.0)))
    M = int(c['num_anchors'])
    res = select_anchors(
        polys, (S, S), mode='multi_anchor', num_anchors=M, min_confidence=c['min_confidence'],
        min_anchor_sep=c['min_anchor_sep'], max_center_dist=c['max_center_dist'],
        vertex_filter=c['vertex_filter'], min_corner_deg=c['min_corner_deg'],
        max_corner_deg=c.get('max_corner_deg', 155.0),
        right_angle_sigma=c.get('right_angle_sigma', 45.0),
        min_edge_frac=c['min_edge_frac'])
    center = np.array([S / 2.0, S / 2.0])
    xy = np.tile(center[None], (M + 1, 1))
    used = np.zeros(M + 1, dtype=bool)
    conf = np.zeros(M + 1)
    used[0], conf[0] = True, 1.0                     # slot 0 = image centre, always available
    if not res.fallback:
        k = min(M, len(res.xy))
        xy[1:1 + k], used[1:1 + k], conf[1:1 + k] = res.xy[:k], True, res.confidence[:k]
    p_for_signals = prob if prob is not None else clean.astype(np.float32)
    sig = mask_signals(p_for_signals, clean, valid)
    sig.update(n_polygons=len(polys), n_vertices=count_vertices(polys), n_vertex_anchors=int(used[1:].sum()),
               lap_var=None if lap_var is None else float(lap_var), anchor_fallback=bool(res.fallback),
               validated=bool(validated))
    rel = geometry_reliability(sig, quality_cfg)
    return dict(mask=clean, polygons=polys, anchor_xy=xy, anchor_used=used, anchor_conf=conf,
                anchor_offset=normalized_offsets(xy, (S, S)), fallback=bool(res.fallback), signals=sig,
                reliability=rel)


# --------------------------------------------------------------------------------------
# geometry features of a set of images
# --------------------------------------------------------------------------------------
class GeometryFeatures(object):
    """hist [n, A, S, 3, F_r, F_t]  raw integrals (uniform / linear / exponential) on the fine grid
    valid_area [n, A, S, F_r, F_t]  cell_area_fine [F_r, F_t]   (same units as hist)"""

    FIELDS = ('keys', 'hist', 'valid_area', 'cell_area_fine', 'anchor_xy', 'anchor_used', 'anchor_conf',
              'anchor_offset', 'fallback', 'reliability', 'lap_var', 'seg_conf', 'entropy', 'building_ratio',
              'n_polygons', 'n_vertices')

    def __init__(self, **kw):
        self.meta = kw.pop('meta', {})
        for k in self.FIELDS:
            setattr(self, k, kw.get(k))
        self._key_index = None

    def __len__(self):
        return len(self.keys)

    def index_of(self, key):
        if self._key_index is None:
            self._key_index = {k: i for i, k in enumerate(self.keys)}
        return self._key_index[key]

    def align(self, keys):
        """Row indices of ``keys`` (raises if one is missing)."""
        if self._key_index is None:
            self._key_index = {k: i for i, k in enumerate(self.keys)}
        missing = [k for k in keys if k not in self._key_index]
        if missing:
            raise KeyError("{} images have no geometry features, e.g. {}".format(len(missing), missing[:3]))
        return np.array([self._key_index[k] for k in keys], dtype=np.int64)

    def take(self, idx):
        kw = {k: (np.asarray(getattr(self, k))[idx] if k != 'cell_area_fine' else self.cell_area_fine)
              for k in self.FIELDS if getattr(self, k) is not None}
        kw['keys'] = [self.keys[i] for i in idx]
        return GeometryFeatures(meta=self.meta, **kw)

    def save(self, path):
        arrs = {k: np.asarray(getattr(self, k)) for k in self.FIELDS if getattr(self, k) is not None}
        arrs['meta_json'] = np.asarray(json.dumps(self.meta, ensure_ascii=False))
        tmp = path + '.tmp.npz'
        np.savez_compressed(tmp, **arrs)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        kw = {k: z[k] for k in cls.FIELDS if k in z.files}
        kw['keys'] = [str(k) for k in kw['keys']]
        return cls(meta=json.loads(str(z['meta_json'])), **kw)

    # ---- descriptor for a given configuration ------------------------------------------
    def weight_slot(self, weight_function, beta=None):
        name = 'exponential' if weight_function == 'exp' else weight_function
        names = [w[0] for w in WEIGHT_SLOTS]
        if name not in names:
            raise ValueError("weight_function must be one of {}".format(names))
        if name == 'exponential' and beta is not None:
            cached_beta = self.meta.get('beta')
            if cached_beta is not None and abs(float(beta) - float(cached_beta)) > 1e-6:
                raise ValueError(
                    "cached exponential integral uses beta={}, requested beta={}. "
                    "Re-run extract_geometry_features with geometry.beta={}".format(
                        cached_beta, beta, beta))
        return names.index(name)

    def descriptor(self, num_rings, num_sectors, weight_function='linear', normalization='raw',
                   min_valid_cell=0.5, beta=None):
        """-> (desc [n, A, S, N_r, N_t] float64, cell_valid [n, A, S, N_r, N_t] bool)"""
        from .lebesgue_descriptor import coarsen
        w = coarsen(np.asarray(self.hist[:, :, :, self.weight_slot(weight_function, beta=beta)], dtype=np.float64),
                    num_rings, num_sectors)
        va = coarsen(np.asarray(self.valid_area, dtype=np.float64), num_rings, num_sectors)
        ca = coarsen(np.asarray(self.cell_area_fine, dtype=np.float64), num_rings, num_sectors)
        cell_valid = (va / ca) >= min_valid_cell
        if normalization == 'cell_average':
            w = w / np.maximum(va, 1e-12) * (va > 0)      # average over the VALID part of the cell
        elif normalization == 'l2':
            w = w / np.maximum(np.sqrt((w ** 2).sum(axis=(-2, -1), keepdims=True)), 1e-12)
        elif normalization != 'raw':
            raise ValueError("normalization must be raw | cell_average | l2")
        return w, cell_valid


def extract_geometry_features(cache, cfg=None, quality_cfg=None, device='cpu', batch_size=64, keys_filter=None,
                              progress=None):
    """MaskCache -> GeometryFeatures (torch batched raster integral on the fine grid)."""
    import torch
    from .lebesgue_descriptor import raster_fine_histogram_torch
    from .lebesgue_core import cell_areas, resolve_radius
    c = geometry_config(cfg)
    meta = cache.read_meta()
    validated = bool(meta.get('segmenter', {}).get('validated', False))
    S = int(c['mask_size'])
    scales = [float(s) for s in c['radius_scales']]
    if c['radius_mode'] == 'normalized':
        r_px = float(c['radius']) * S / 2.0
        if c['scale_normalization']:
            pa, unit = 1.0 / (r_px * r_px), 'normalized (R = 1)'     # scale-free: the disc has area pi
        else:
            pa, unit = 1.0, 'pixel^2'
    else:
        r_px, pa, unit = resolve_radius(c['radius'], c['radius_mode'], (S, S), c['gsd'])
    weights = (('uniform', 1.0), ('linear', 1.0), ('exponential', float(c['beta'])))
    out = {k: [] for k in GeometryFeatures.FIELDS if k not in ('cell_area_fine',)}
    wanted = None if keys_filter is None else set(keys_filter)
    n_done = 0
    for shard in cache.iter_shards():
        if shard['size'] != S:
            raise ValueError("mask cache size {} != geometry.mask_size {}".format(shard['size'], S))
        sel = [i for i, k in enumerate(shard['keys']) if wanted is None or k in wanted]
        if not sel:
            continue
        infos, masks = [], []
        for i in sel:
            prob = soft_to_size(shard['soft'][i], S)
            info = analyse_mask(shard['binary'][i], prob, c, lap_var=float(shard['lap_var'][i]),
                                validated=validated, quality_cfg=quality_cfg)
            infos.append(info)
            masks.append(prob if c['use_soft_mask'] else info['mask'].astype(np.float32))
        masks = np.stack(masks, 0)
        anchors = np.stack([inf['anchor_xy'] for inf in infos], 0).astype(np.float32)
        hists, vas = [], []
        for b0 in range(0, len(sel), batch_size):
            m = torch.from_numpy(masks[b0:b0 + batch_size]).to(device)
            a = torch.from_numpy(anchors[b0:b0 + batch_size]).to(device)
            hs, vs = [], []
            for sc in scales:
                rp = r_px * sc
                pas = (1.0 / (rp * rp)) if unit.startswith('normalized') else pa
                h, va = raster_fine_histogram_torch(m, a, rp, c['fine_rings'], c['fine_sectors'], weights,
                                                    supersample=c['supersample'], pixel_area=pas)
                hs.append(h)
                vs.append(va)
            hists.append(torch.stack(hs, 2).cpu().numpy())      # [b, A, S, 3, Fr, Ft]
            vas.append(torch.stack(vs, 2).cpu().numpy())        # [b, A, S, Fr, Ft]
        out['keys'].extend(shard['keys'][i] for i in sel)
        out['hist'].append(np.concatenate(hists, 0).astype(np.float32))
        out['valid_area'].append(np.concatenate(vas, 0).astype(np.float32))
        out['anchor_xy'].append(anchors)
        out['anchor_used'].append(np.stack([inf['anchor_used'] for inf in infos], 0))
        out['anchor_conf'].append(np.stack([inf['anchor_conf'] for inf in infos], 0).astype(np.float32))
        out['anchor_offset'].append(np.stack([inf['anchor_offset'] for inf in infos], 0).astype(np.float32))
        out['fallback'].append(np.array([inf['fallback'] for inf in infos], dtype=bool))
        out['reliability'].append(np.array([inf['reliability'] for inf in infos], dtype=np.float32))
        out['lap_var'].append(shard['lap_var'][sel].astype(np.float32))
        out['seg_conf'].append(np.array([inf['signals']['seg_confidence'] for inf in infos], dtype=np.float32))
        out['entropy'].append(np.array([inf['signals']['entropy'] for inf in infos], dtype=np.float32))
        out['building_ratio'].append(np.array([inf['signals']['building_ratio'] for inf in infos], dtype=np.float32))
        out['n_polygons'].append(np.array([inf['signals']['n_polygons'] for inf in infos], dtype=np.int32))
        out['n_vertices'].append(np.array([inf['signals']['n_vertices'] for inf in infos], dtype=np.int32))
        n_done += len(sel)
        if progress:
            progress(n_done)
    if not out['keys']:
        raise ValueError("no image selected from the mask cache {}".format(cache.directory))
    kw = {k: (v if k == 'keys' else np.concatenate(v, 0)) for k, v in out.items()}
    if unit.startswith('normalized'):
        kw['cell_area_fine'] = cell_areas(c['fine_rings'], c['fine_sectors'], 1.0, 1.0)   # same for every scale
    else:
        kw['cell_area_fine'] = cell_areas(c['fine_rings'], c['fine_sectors'], r_px, pa)
        if len(scales) > 1 or scales[0] != 1.0:
            raise ValueError("radius_scales other than [1.0] need scale_normalization=true (normalised units)")
    feats = GeometryFeatures(meta=dict(geometry=c, unit=unit, radius_px=r_px, scales=scales, beta=float(c['beta']),
                                       segmenter=meta.get('segmenter', {}), validated=validated,
                                       weight_slots=[w[0] for w in weights]), **kw)
    return feats
