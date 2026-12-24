# -*- coding: utf-8 -*-
"""Anchor x* selection (NumPy only).

    x* = argmin_{v in V} || v - c ||_2          c = image centre, V = reliable building vertices

Why the image centre: in the Lebesgue paper (Section 4.2) x* is the building-polygon vertex nearest
to the orthogonal projection of the UAV onto the ground plane.  DenseUAV gives only the image at
inference time, so the image centre is used as an APPROXIMATION of that projection (valid for a
calibrated, nadir-looking camera).  The centre of the UAV frame and the centre of the satellite
tile are not guaranteed to be the same ground point, and the two views choose their vertex
independently -> the two x* may be different physical corners.  ``multi_anchor`` exists for that.

No ground truth (GPS, heading) is used anywhere in this file.

modes
    image_center    x* = c                                  (no vertex needed)
    nearest_vertex  x* = reliable vertex nearest to c       (fallback: c, anchor_valid = False)
    multi_anchor    Top-M reliable vertices nearest to c, at least ``min_anchor_sep`` apart
"""
from __future__ import division, print_function

import numpy as np

MODES = ('image_center', 'nearest_vertex', 'multi_anchor')


class AnchorResult(object):
    __slots__ = ('xy', 'confidence', 'valid', 'mode', 'fallback', 'n_candidates', 'center')

    def __init__(self, xy, confidence, valid, mode, fallback, n_candidates, center):
        self.xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)      # anchor_xy   [M, 2]
        self.confidence = np.asarray(confidence, dtype=np.float64)    # anchor_confidence [M]
        self.valid = np.asarray(valid, dtype=bool)                    # anchor_valid [M]
        self.mode = mode
        self.fallback = bool(fallback)       # True -> no reliable vertex, the centre was used instead
        self.n_candidates = int(n_candidates)
        self.center = np.asarray(center, dtype=np.float64)

    def padded(self, m):
        """Fixed-size arrays for batching: (xy [m,2], confidence [m], valid [m])."""
        xy = np.tile(self.center[None], (m, 1))
        conf = np.zeros(m)
        val = np.zeros(m, dtype=bool)
        k = min(m, len(self.xy))
        xy[:k], conf[:k], val[:k] = self.xy[:k], self.confidence[:k], self.valid[:k]
        return xy, conf, val


def vertex_candidates(polygons, image_hw, vertex_filter='reliable', min_corner_deg=20.0, full_corner_deg=45.0,
                      max_corner_deg=155.0, right_angle_sigma=45.0, min_edge_frac=0.02, min_polygon_prob=0.0,
                      exclude_border=True):
    """All building vertices with a confidence in [0, 1].

    confidence = polygon_prob * corner_score * right_angle_factor
        polygon_prob       : mean soft probability of the building the vertex belongs to
        corner_score       : clip(deflection / full_corner_deg, 0, 1); deflection = |180 - interior angle|
                             (a straight contour point has deflection 0, a right-angle corner 90)
        right_angle_factor : smooth bonus peaking at 90 deg (true orthogonal roof corner x*) and
                             down-weighting shallow bends or acute segmentation spikes (> max_corner_deg).
    'reliable' drops: vertices on the image border (they are cut by the frame, not real corners),
    corners flatter than min_corner_deg or sharper than max_corner_deg (hairline spikes), corners whose
    shorter edge is below min_edge_frac * min(H, W), polygons with mean probability below min_polygon_prob.
    vertex_filter='none' keeps every vertex (the literal argmin over the whole vertex set).
    """
    H, W = image_hw
    xs, confs = [], []
    min_edge = min_edge_frac * min(H, W)
    for p in polygons:
        defl = p.corner_deflection_deg
        corner = np.clip(defl / max(full_corner_deg, 1e-6), 0.0, 1.0)
        if right_angle_sigma and right_angle_sigma > 0:
            ra_factor = 0.5 + 0.5 * np.exp(-0.5 * ((defl - 90.0) / float(right_angle_sigma)) ** 2)
            corner = corner * ra_factor
        conf = p.mean_prob * corner
        keep = np.ones(len(p.vertices), dtype=bool)
        if vertex_filter == 'reliable':
            keep &= defl >= min_corner_deg
            if max_corner_deg and max_corner_deg < 180.0:
                keep &= defl <= max_corner_deg
            keep &= p.min_edge >= min_edge
            keep &= p.mean_prob >= min_polygon_prob
            if exclude_border:
                keep &= ~p.on_border
        elif vertex_filter != 'none':
            raise ValueError("vertex_filter must be 'reliable' or 'none'")
        xs.append(p.vertices[keep])
        confs.append(conf[keep])
    if not xs:
        return np.zeros((0, 2)), np.zeros(0)
    return np.concatenate(xs, 0), np.concatenate(confs, 0)


def select_anchors(polygons, image_hw, mode='nearest_vertex', num_anchors=3, min_confidence=0.2,
                   min_anchor_sep=0.08, max_center_dist=None, center=None, **vertex_kwargs):
    """Returns AnchorResult(anchor_xy, anchor_confidence, anchor_valid, fallback ...).

    min_anchor_sep / max_center_dist are fractions of min(H, W).
    Never raises on images without buildings: it falls back to the image centre and reports it.
    """
    if mode not in MODES:
        raise ValueError("anchor_mode must be one of {}".format(MODES))
    H, W = image_hw
    c = np.array([W / 2.0, H / 2.0]) if center is None else np.asarray(center, dtype=np.float64)
    if mode == 'image_center':
        return AnchorResult([c], [1.0], [True], mode, False, 0, c)

    xy, conf = vertex_candidates(polygons or [], image_hw, **vertex_kwargs)
    ok = conf >= min_confidence
    xy, conf = xy[ok], conf[ok]
    if len(xy) and max_center_dist is not None:
        d = np.linalg.norm(xy - c, axis=1)
        ok = d <= max_center_dist * min(H, W)
        xy, conf = xy[ok], conf[ok]
    n_cand = len(xy)
    if n_cand == 0:
        return AnchorResult([c], [0.0], [False], mode, True, 0, c)

    d = np.linalg.norm(xy - c, axis=1)
    order = np.argsort(d, kind='stable')
    if mode == 'nearest_vertex':
        i = order[0]
        return AnchorResult([xy[i]], [conf[i]], [True], mode, False, n_cand, c)

    # multi_anchor: greedy Top-M by distance to the centre with a minimum mutual separation
    sep = min_anchor_sep * min(H, W)
    chosen = []
    for i in order:
        if all(np.linalg.norm(xy[i] - xy[j]) >= sep for j in chosen):
            chosen.append(i)
        if len(chosen) >= int(num_anchors):
            break
    return AnchorResult(xy[chosen], conf[chosen], np.ones(len(chosen), dtype=bool), mode, False, n_cand, c)


def normalized_offsets(anchor_xy, image_hw, center=None):
    """Anchor offsets from the centre in units of min(H, W)/2, with y pointing UP (same orientation as
    the descriptor angle).  Used by the multi-anchor relative-position constraint."""
    H, W = image_hw
    c = np.array([W / 2.0, H / 2.0]) if center is None else np.asarray(center, dtype=np.float64)
    o = (np.asarray(anchor_xy, dtype=np.float64).reshape(-1, 2) - c) / (min(H, W) / 2.0)
    o[:, 1] = -o[:, 1]
    return o
