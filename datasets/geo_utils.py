# -*- coding: utf-8 -*-
"""GPS utilities used ONLY with the TRAIN split of DenseUAV.

Format of Dense_GPS_*.txt (verified on the released dataset files):

    <split>/<view>/<class_id>/<file>  E<longitude>  N<latitude>  <height>
    train/satellite/000000/H80.tif E120.38756038888889 N30.324137722222222 94.606

NOTE: the DenseUAV README says "path latitude longitude height", but the real
files store LONGITUDE first (prefix E) and LATITUDE second (prefix N).  We
therefore parse coordinates by their E/W/N/S prefix and never by position.
Coordinates are NEVER inferred from folder names: the folder name is only used
as the class key that the dataloader already uses as label.

Distances are Haversine distances in metres with the same Earth radius as
``evaluateDistance.latlog2meter`` (6378.137 km), so the loss and the MA@K
evaluator measure distance the same way.
"""
from __future__ import print_function

import math
import os
from collections import Counter, defaultdict

import numpy as np

EARTH_RADIUS_M = 6378137.0  # identical to evaluateDistance.latlog2meter (6378.137 km)


# ----------------------------------------------------------------------------
# Distances
# ----------------------------------------------------------------------------
def haversine_m(lat1, lon1, lat2, lon2):
    """Haversine distance in metres. Inputs in DEGREES, numpy-broadcastable."""
    lat1 = np.radians(np.asarray(lat1, dtype=np.float64))
    lon1 = np.radians(np.asarray(lon1, dtype=np.float64))
    lat2 = np.radians(np.asarray(lat2, dtype=np.float64))
    lon2 = np.radians(np.asarray(lon2, dtype=np.float64))
    dlat = lat1 - lat2
    dlon = lon1 - lon2
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def pairwise_haversine_torch(lat_rad, lon_rad):
    """[B] latitude/longitude in RADIANS (torch, float64 recommended) -> [B, B] metres."""
    import torch
    dlat = lat_rad[:, None] - lat_rad[None, :]
    dlon = lon_rad[:, None] - lon_rad[None, :]
    a = torch.sin(dlat / 2.0) ** 2 + \
        torch.cos(lat_rad)[:, None] * torch.cos(lat_rad)[None, :] * torch.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * torch.asin(torch.sqrt(torch.clamp(a, 0.0, 1.0)))


# ----------------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------------
def _split_path(p):
    return [x for x in p.replace('\\', '/').split('/') if x]


def _parse_coord_token(tok):
    t = tok.strip()
    head = t[0].upper()
    if head in 'EWNS':
        val = float(t[1:])
        if head in 'WS':
            val = -val
        return ('lon' if head in 'EW' else 'lat'), val
    return None, float(t)


def parse_gps_file(gps_file, split='train', gps_order='auto'):
    """Parse a Dense_GPS_*.txt file.

    Returns (entries, stats) where entries[class_name] = list of
    (lat_deg, lon_deg, height, path) for lines that belong to ``split``.
    Lines of any other split (e.g. ``test/...``) are ignored and counted.
    """
    if not os.path.isfile(gps_file):
        raise FileNotFoundError("GPS file not found: {}".format(gps_file))
    entries = defaultdict(list)
    stats = dict(n_lines=0, n_used=0, n_other_split=0, n_bad=0,
                 views=Counter(), bad_examples=[])

    def bad(ln, line, why):
        stats['n_bad'] += 1
        if len(stats['bad_examples']) < 5:
            stats['bad_examples'].append("line {}: {} ({})".format(ln, line[:80], why))

    with open(gps_file, 'r', encoding='utf-8') as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            stats['n_lines'] += 1
            toks = line.split()
            if len(toks) < 3:
                bad(ln, line, 'less than 3 tokens')
                continue
            parts = _split_path(toks[0])
            if len(parts) < 2:
                bad(ln, line, 'path has no class folder')
                continue
            cls = parts[-2]
            if split is not None:
                if parts[0] in ('train', 'test'):
                    line_split = parts[0]
                elif split in parts:
                    line_split = split
                elif 'train' in parts or 'test' in parts:
                    line_split = 'other'
                else:
                    line_split = None
                if line_split != split:
                    stats['n_other_split'] += 1
                    continue
            try:
                a1, v1 = _parse_coord_token(toks[1])
                a2, v2 = _parse_coord_token(toks[2])
            except (ValueError, IndexError):
                bad(ln, line, 'cannot parse coordinates')
                continue
            if a1 is not None and a2 is not None:
                if {a1, a2} != {'lat', 'lon'}:
                    bad(ln, line, 'need one E/W and one N/S token')
                    continue
                lat = v1 if a1 == 'lat' else v2
                lon = v2 if a1 == 'lat' else v1
            else:
                if gps_order == 'latlon':
                    lat, lon = v1, v2
                elif gps_order == 'lonlat':
                    lon, lat = v1, v2
                else:
                    raise ValueError(
                        "GPS file {} has coordinates without E/N prefixes (line {}). "
                        "Refusing to guess the order: pass --gps_order latlon or lonlat."
                        .format(gps_file, ln))
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                bad(ln, line, 'coordinate out of range')
                continue
            height = float(toks[3]) if len(toks) > 3 else float('nan')
            if len(parts) >= 3:
                stats['views'][parts[-3]] += 1
            entries[cls].append((lat, lon, height, toks[0]))
            stats['n_used'] += 1
    stats['views'] = dict(stats['views'])
    return entries, stats


# ----------------------------------------------------------------------------
# Neighbourhoods
# ----------------------------------------------------------------------------
def build_neighbors(latlon, valid, radius_m, min_dist_m, chunk=1024):
    """For every class i return neighbours j != i with min_dist_m < d(i,j) <= radius_m.

    Pairs with d <= min_dist_m are treated as the SAME location and are never
    used as "different but nearby" pairs.
    """
    n = latlon.shape[0]
    neighbors = [np.zeros(0, dtype=np.int64) for _ in range(n)]
    neighbor_dists = [np.zeros(0, dtype=np.float64) for _ in range(n)]
    nn_dist = np.full(n, np.nan)
    idx = np.where(valid)[0]
    if len(idx) == 0:
        return neighbors, neighbor_dists, nn_dist, 0
    lat = latlon[idx, 0]
    lon = latlon[idx, 1]
    n_dup_directed = 0
    for s in range(0, len(idx), chunk):
        e = min(len(idx), s + chunk)
        D = haversine_m(lat[s:e, None], lon[s:e, None], lat[None, :], lon[None, :])
        for r in range(e - s):
            d = D[r]
            d[s + r] = np.inf  # self
            dup = d <= min_dist_m
            n_dup_directed += int(dup.sum())
            m = (~dup) & (d <= radius_m)
            i = idx[s + r]
            order = np.argsort(d[m], kind='stable')
            neighbors[i] = idx[m][order]
            neighbor_dists[i] = d[m][order]
            far = d[~dup]
            far = far[np.isfinite(far)]
            if far.size:
                nn_dist[i] = far.min()
    return neighbors, neighbor_dists, nn_dist, n_dup_directed // 2


class GeoMeta(object):
    """GPS + neighbourhood information for the TRAIN classes (indexed like the labels)."""

    def __init__(self, class_names, latlon, valid, neighbors, neighbor_dists,
                 radius_m, min_dist_m, report):
        self.class_names = list(class_names)
        self.latlon = latlon            # [N, 2] (lat, lon) degrees, NaN if missing
        self.valid = valid              # [N] bool
        self.neighbors = neighbors      # list of int arrays (sorted by distance)
        self.neighbor_dists = neighbor_dists
        self.radius_m = float(radius_m)
        self.min_dist_m = float(min_dist_m)
        self.report = report            # JSON-serialisable summary

    @property
    def num_classes(self):
        return len(self.class_names)


def build_geo_meta(gps_file, class_names, radius_m=60.0, min_dist_m=1.0,
                   split='train', gps_order='auto', strict=False, log=print):
    """Map train class index -> GPS and build neighbourhoods. Uses only ``split`` lines."""
    entries, stats = parse_gps_file(gps_file, split=split, gps_order=gps_order)
    n = len(class_names)
    latlon = np.full((n, 2), np.nan, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    max_dev = 0.0
    inconsistent = []
    for i, c in enumerate(class_names):
        e = entries.get(c)
        if not e:
            continue
        arr = np.array([[x[0], x[1]] for x in e], dtype=np.float64)
        dev = float(haversine_m(arr[0, 0], arr[0, 1], arr[:, 0], arr[:, 1]).max())
        max_dev = max(max_dev, dev)
        if dev > 1.0:
            inconsistent.append((c, dev))
        latlon[i] = arr.mean(axis=0)
        valid[i] = True
    missing = [c for c, v in zip(class_names, valid) if not v]
    extra = sorted(set(entries.keys()) - set(class_names))
    if strict and missing:
        raise ValueError("{} train classes have no GPS in {} (e.g. {})".format(
            len(missing), gps_file, missing[:5]))

    neighbors, neighbor_dists, nn_dist, n_dup = build_neighbors(
        latlon, valid, radius_m, min_dist_m)
    counts = np.array([len(x) for x in neighbors])
    cv = counts[valid] if valid.any() else np.zeros(1)
    nnv = nn_dist[np.isfinite(nn_dist)]
    report = dict(
        gps_file=os.path.abspath(gps_file),
        split_used=split,
        format="path E<lon> N<lat> height  (parsed by E/N prefix)",
        n_lines=stats['n_lines'], n_lines_used=stats['n_used'],
        n_lines_ignored_other_split=stats['n_other_split'],
        n_lines_bad=stats['n_bad'], bad_examples=stats['bad_examples'],
        views=stats['views'],
        n_classes_dataset=n, n_classes_with_gps=int(valid.sum()),
        n_classes_missing_gps=len(missing), missing_examples=missing[:10],
        n_gps_classes_not_in_dataset=len(extra),
        max_intra_class_coord_dev_m=round(max_dev, 4),
        n_inconsistent_classes=len(inconsistent),
        radius_m=float(radius_m), min_dist_m=float(min_dist_m),
        n_duplicate_location_pairs=int(n_dup),
        nn_dist_m=dict(min=float(nnv.min()) if nnv.size else None,
                       median=float(np.median(nnv)) if nnv.size else None,
                       max=float(nnv.max()) if nnv.size else None),
        neighbors_per_class=dict(mean=float(cv.mean()), median=float(np.median(cv)),
                                 min=int(cv.min()), max=int(cv.max())),
        n_classes_without_neighbor=int(((counts == 0) & valid).sum()),
        n_unique_neighbor_pairs=int(counts.sum() // 2),
    )
    meta = GeoMeta(class_names, latlon, valid, neighbors, neighbor_dists,
                   radius_m, min_dist_m, report)
    if log is not None:
        log("[GeoMeta] GPS file: {} (split='{}', lines used {}/{}, ignored other-split {}, bad {})".format(
            gps_file, split, stats['n_used'], stats['n_lines'], stats['n_other_split'], stats['n_bad']))
        log("[GeoMeta] classes with GPS {}/{} | missing {} | max intra-class deviation {:.3f} m".format(
            int(valid.sum()), n, len(missing), max_dev))
        log("[GeoMeta] radius {:.1f} m, min_dist {:.1f} m -> neighbours/class mean {:.2f} (min {}, max {}), "
            "isolated {}, unique pairs {}, same-location pairs excluded {}".format(
                radius_m, min_dist_m, report['neighbors_per_class']['mean'],
                report['neighbors_per_class']['min'], report['neighbors_per_class']['max'],
                report['n_classes_without_neighbor'], report['n_unique_neighbor_pairs'], n_dup))
        if inconsistent:
            log("[GeoMeta][WARN] {} classes have GPS entries that disagree by >1 m (e.g. {})".format(
                len(inconsistent), inconsistent[:3]))
        if missing:
            log("[GeoMeta][WARN] {} classes have no GPS; they are excluded from geo pairs".format(len(missing)))
    return meta


def default_gps_file(data_dir):
    """<root>/train -> <root>/Dense_GPS_train.txt"""
    root = os.path.dirname(os.path.normpath(data_dir))
    return os.path.join(root, 'Dense_GPS_train.txt')


def latlog2meter(lata, loga, latb, logb):
    """Exact copy of evaluateDistance.latlog2meter (kept for cross-checks)."""
    EARTH_RADIUS = 6378.137
    PI = math.pi
    lat_a = lata * PI / 180
    lat_b = latb * PI / 180
    a = lat_a - lat_b
    b = loga * PI / 180 - logb * PI / 180
    dis = 2 * math.asin(math.sqrt(math.pow(math.sin(a / 2), 2) +
                                  math.cos(lat_a) * math.cos(lat_b) * math.pow(math.sin(b / 2), 2)))
    return EARTH_RADIUS * dis * 1000
