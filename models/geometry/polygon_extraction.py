# -*- coding: utf-8 -*-
"""Binary building mask -> building polygons (NumPy / OpenCV only).

    polys = extract_polygons(binary, soft=prob)     # list[BuildingPolygon]

Vertices are returned in CONTINUOUS image coordinates (pixel (i, j) centre = (j + 0.5, i + 0.5)),
the same convention as the Lebesgue integral.
"""
from __future__ import division, print_function

import math
import cv2
import numpy as np


class BuildingPolygon(object):
    __slots__ = ('vertices', 'holes', 'area', 'perimeter', 'mean_prob', 'corner_deflection_deg',
                 'min_edge', 'on_border')

    def __init__(self, vertices, holes, area, perimeter, mean_prob, corner_deflection_deg, min_edge, on_border):
        self.vertices = vertices                              # [n, 2] float64 (x, y)
        self.holes = holes                                    # list of [m, 2]
        self.area = float(area)                               # pixel^2 (of the raster component)
        self.perimeter = float(perimeter)
        self.mean_prob = float(mean_prob)                     # mean soft probability inside (1.0 if no soft mask)
        self.corner_deflection_deg = corner_deflection_deg    # [n] |180 - interior angle|, 90 = right angle
        self.min_edge = min_edge                              # [n] shorter of the two edges meeting at the vertex
        self.on_border = on_border                            # [n] bool: vertex within border_margin of the frame

    def as_shapely_input(self):
        return (self.vertices, self.holes)


def clean_binary_mask(binary, min_component_frac=0.002, open_ksize=3, close_ksize=5):
    """Morphological open/close + removal of small connected components.  -> uint8 {0,1}"""
    m = (np.asarray(binary) > 0).astype(np.uint8)
    if open_ksize and open_ksize > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize,) * 2))
    if close_ksize and close_ksize > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize,) * 2))
    if min_component_frac and min_component_frac > 0:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        min_area = min_component_frac * m.size
        keep = np.zeros(n, dtype=bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
        m = keep[lab].astype(np.uint8)
    return m


def _corner_stats(v):
    n = len(v)
    prev = v[(np.arange(n) - 1) % n]
    nxt = v[(np.arange(n) + 1) % n]
    a = prev - v
    b = nxt - v
    la = np.linalg.norm(a, axis=1)
    lb = np.linalg.norm(b, axis=1)
    cosang = (a * b).sum(1) / np.maximum(la * lb, 1e-12)
    interior = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))     # angle between the two edges
    return np.abs(180.0 - interior), np.minimum(la, lb)


def _line_intersection(p1, d1, p2, d2, eps=1e-9):
    """Intersection of p1 + t * d1 and p2 + s * d2 in 2D, or None if nearly parallel."""
    det = float(d1[0] * d2[1] - d1[1] * d2[0])
    if abs(det) <= eps:
        return None
    dx, dy = float(p2[0] - p1[0]), float(p2[1] - p1[1])
    t = (dx * d2[1] - dy * d2[0]) / det
    return np.array([p1[0] + t * d1[0], p1[1] + t * d1[1]], dtype=np.float64)


def regularize_building_polygon(vertices, image_hw=None, chamfer_px=6.0, collinear_deg=20.0,
                                ortho_snap_deg=18.0, border_margin=2.0):
    """Recover crisp 90-degree building corners from rounded/stair-stepped segmentation contours.

    1. Prune near-collinear wall wobbles (deflection < collinear_deg) unless on the image border.
    2. Collapse short bevel/chamfer edges (rounded corners split into two ~45-degree steps between two
       longer walls) back into their sharp wall-line intersection, clamped within 1.5 * chamfer_px.
    3. Estimate the length-weighted 4-fold dominant building axis and snap near-orthogonal edges
       (within ortho_snap_deg) onto the orthogonal frame, re-intersecting consecutive perpendicular walls.
    """
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 2).copy()
    if len(v) < 3:
        return v

    def _is_border(pts):
        if image_hw is None:
            return np.zeros(len(pts), dtype=bool)
        H, W = image_hw
        return ((pts[:, 0] <= border_margin) | (pts[:, 1] <= border_margin) |
                (pts[:, 0] >= W - border_margin) | (pts[:, 1] >= H - border_margin))

    # Step 1: drop near-collinear interior vertices iteratively
    for _ in range(3):
        if len(v) <= 3:
            break
        defl, _ = _corner_stats(v)
        bord = _is_border(v)
        drop = (defl < collinear_deg) & (~bord)
        if not drop.any() or (len(v) - int(drop.sum())) < 3:
            break
        # drop the flattest vertex first to keep topology stable
        idx_flat = int(np.argmin(np.where(bord, 360.0, defl)))
        if defl[idx_flat] >= collinear_deg:
            break
        v = np.delete(v, idx_flat, axis=0)

    # Step 2: collapse short chamfer bevels between two longer non-parallel walls
    if chamfer_px and chamfer_px > 0 and len(v) >= 4:
        changed = True
        guards = 0
        while changed and len(v) >= 4 and guards < 16:
            changed = False
            guards += 1
            n = len(v)
            bord = _is_border(v)
            for i in range(n):
                j = (i + 1) % n
                if bord[i] or bord[j]:
                    continue
                e_cham = v[j] - v[i]
                l_cham = float(np.linalg.norm(e_cham))
                if l_cham > chamfer_px:
                    continue
                im1 = (i - 1) % n
                jp1 = (j + 1) % n
                d_prev = v[i] - v[im1]
                d_next = v[jp1] - v[j]
                l_prev = float(np.linalg.norm(d_prev))
                l_next = float(np.linalg.norm(d_next))
                if min(l_prev, l_next) < max(1.5 * l_cham, 2.0):
                    continue
                u_prev = d_prev / max(l_prev, 1e-12)
                u_next = d_next / max(l_next, 1e-12)
                turn_deg = float(np.degrees(np.arccos(np.clip(np.dot(u_prev, u_next), -1.0, 1.0))))
                if not (55.0 <= turn_deg <= 125.0):
                    continue
                inter = _line_intersection(v[im1], u_prev, v[j], u_next)
                if inter is None:
                    continue
                mid = 0.5 * (v[i] + v[j])
                if float(np.linalg.norm(inter - mid)) <= 1.5 * max(chamfer_px, l_cham):
                    keep_idx = [k for k in range(n) if k != j]
                    new_v = v[keep_idx].copy()
                    pos_i = keep_idx.index(i)
                    new_v[pos_i] = inter
                    if image_hw is not None:
                        H, W = image_hw
                        new_v[:, 0] = np.clip(new_v[:, 0], 0.5, W - 0.5)
                        new_v[:, 1] = np.clip(new_v[:, 1], 0.5, H - 0.5)
                    v = new_v
                    changed = True
                    break

    # Step 3: snap near-orthogonal walls to the length-weighted 4-fold dominant building orientation
    if ortho_snap_deg and ortho_snap_deg > 0 and len(v) >= 4:
        n = len(v)
        nxt = v[(np.arange(n) + 1) % n]
        edges = nxt - v
        lengths = np.linalg.norm(edges, axis=1)
        valid_e = lengths > 1.0
        if valid_e.sum() >= 2:
            ang = np.arctan2(edges[valid_e, 1], edges[valid_e, 0])
            c4 = float(np.sum(lengths[valid_e] * np.cos(4.0 * ang)))
            s4 = float(np.sum(lengths[valid_e] * np.sin(4.0 * ang)))
            if math.hypot(c4, s4) > 0.25 * float(np.sum(lengths[valid_e])):
                phi = 0.25 * math.atan2(s4, c4)
                axes = np.array([[math.cos(phi), math.sin(phi)],
                                 [-math.sin(phi), math.cos(phi)]], dtype=np.float64)
                snapped_dirs = []
                is_snapped = np.zeros(n, dtype=bool)
                cos_thr = math.cos(math.radians(float(ortho_snap_deg)))
                for i in range(n):
                    if lengths[i] <= 1.0:
                        snapped_dirs.append(edges[i])
                        continue
                    u = edges[i] / lengths[i]
                    dots = axes @ u
                    axis_id = int(np.argmax(np.abs(dots)))
                    if abs(float(dots[axis_id])) >= cos_thr:
                        snapped_dirs.append(np.sign(dots[axis_id]) * axes[axis_id])
                        is_snapped[i] = True
                    else:
                        snapped_dirs.append(u)
                mids = 0.5 * (v + nxt)
                bord = _is_border(v)
                new_v = v.copy()
                for i in range(n):
                    im1 = (i - 1) % n
                    if bord[i] or not (is_snapped[im1] and is_snapped[i]):
                        continue
                    d_a, d_b = snapped_dirs[im1], snapped_dirs[i]
                    if abs(float(np.dot(d_a, d_b))) > 0.25:
                        continue  # same axis (collinear), keep original vertex or handled earlier
                    inter = _line_intersection(mids[im1], d_a, mids[i], d_b)
                    if inter is not None and float(np.linalg.norm(inter - v[i])) <= max(4.0, 0.25 * min(lengths[im1], lengths[i])):
                        new_v[i] = inter
                if image_hw is not None:
                    H, W = image_hw
                    new_v[:, 0] = np.clip(new_v[:, 0], 0.5, W - 0.5)
                    new_v[:, 1] = np.clip(new_v[:, 1], 0.5, H - 0.5)
                v = new_v
    return v


def extract_polygons(binary, soft=None, min_area_frac=0.002, epsilon_frac=0.01, min_vertices=3,
                     border_margin=2.0, max_polygons=64, clean=True, open_ksize=3, close_ksize=5,
                     orthogonalize=True, chamfer_frac=0.025, ortho_snap_deg=18.0):
    """cv2.findContours (RETR_CCOMP: outer boundaries + holes) -> cv2.approxPolyDP (+ orthogonalization).

    min_area_frac : contours smaller than this fraction of the image are noise
    epsilon_frac  : approxPolyDP tolerance = epsilon_frac * min(H, W) pixels (independent of the
                    polygon size: a perimeter-relative tolerance over-simplifies large merged regions)
    orthogonalize : sharpen rounded/chamfered building corners and snap near-90-degree walls
    Returns polygons sorted by decreasing area.  Never raises on an empty / noisy mask.
    """
    binary = np.asarray(binary)
    if binary.ndim != 2:
        raise ValueError("binary mask must be [H, W]")
    H, W = binary.shape
    m = clean_binary_mask(binary, min_area_frac, open_ksize, close_ksize) if clean else (binary > 0).astype(np.uint8)
    if m.sum() == 0:
        return []
    contours, hierarchy = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(contours) == 0:
        return []
    hierarchy = hierarchy[0]
    min_area = min_area_frac * H * W
    eps_px = max(1.0, epsilon_frac * min(H, W))
    polys = []
    for idx, cnt in enumerate(contours):
        if hierarchy[idx][3] != -1:            # a hole, attached to its parent below
            continue
        area = cv2.contourArea(cnt)
        if area < min_area or len(cnt) < 3:
            continue
        per = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps_px, True)
        if len(approx) < max(3, min_vertices):
            continue
        v = approx[:, 0, :].astype(np.float64) + 0.5
        if orthogonalize and len(v) >= 4:
            cham_px = max(2.0, float(chamfer_frac) * min(H, W))
            v_reg = regularize_building_polygon(
                v, image_hw=(H, W), chamfer_px=cham_px, ortho_snap_deg=ortho_snap_deg,
                border_margin=border_margin)
            if len(v_reg) >= max(3, min_vertices):
                v = v_reg
        holes = []
        child = hierarchy[idx][2]
        while child != -1:
            hc = contours[child]
            if cv2.contourArea(hc) >= 0.25 * min_area and len(hc) >= 3:
                ha = cv2.approxPolyDP(hc, eps_px, True)
                if len(ha) >= 3:
                    holes.append(ha[:, 0, :].astype(np.float64) + 0.5)
            child = hierarchy[child][0]
        if soft is not None:
            comp = np.zeros((H, W), dtype=np.uint8)
            cv2.drawContours(comp, [cnt], -1, 1, thickness=-1)
            sel = comp > 0
            mean_prob = float(np.asarray(soft, dtype=np.float64)[sel].mean()) if sel.any() else 0.0
        else:
            mean_prob = 1.0
        defl, min_edge = _corner_stats(v)
        on_border = ((v[:, 0] <= border_margin) | (v[:, 1] <= border_margin) |
                     (v[:, 0] >= W - border_margin) | (v[:, 1] >= H - border_margin))
        polys.append(BuildingPolygon(v, holes, area, per, mean_prob, defl, min_edge, on_border))
    polys.sort(key=lambda p: -p.area)
    return polys[:max_polygons]


def polygons_to_mask(polygons, image_hw):
    """Rasterise polygons back (for visual checks / polygon-vs-raster comparison)."""
    H, W = image_hw
    out = np.zeros((H, W), dtype=np.uint8)
    for p in polygons:
        cv2.fillPoly(out, [np.round(p.vertices - 0.5).astype(np.int32)], 1)
        for h in p.holes:
            cv2.fillPoly(out, [np.round(h - 0.5).astype(np.int32)], 0)
    return out


def count_vertices(polygons):
    return int(sum(len(p.vertices) for p in polygons))


def polygon_summary(polygons):
    return dict(n_polygons=len(polygons), n_vertices=count_vertices(polygons),
                total_area=float(sum(p.area for p in polygons)),
                largest_area=float(polygons[0].area) if polygons else 0.0)


__all__ = ['BuildingPolygon', 'clean_binary_mask', 'regularize_building_polygon', 'extract_polygons',
           'polygons_to_mask', 'count_vertices', 'polygon_summary']
