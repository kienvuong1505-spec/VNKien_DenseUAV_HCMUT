# -*- coding: utf-8 -*-
"""Ring-sector Lebesgue integrals of a building mask (NumPy / Shapely, no torch).

Building-Mask variant (developed FROM the Lebesgue-integral framework of
"Lebesgue Integral-based Shape Vector Descriptors", it is NOT the paper's formula (3.3)):

    w_{k,j}(x*) = INT_{B  n  U_{k,j}(x*)} f(|xi - x*|) dA(xi)
                = INT_{theta_{j-1}}^{theta_j} INT_{R_{k-1}}^{R_k} M(x* + r e_theta) f(r) r dr dtheta

    B        building region (segmentation), M its indicator (or a soft probability in [0, 1])
    U_{k,j}  ring-sector cell: R_{k-1} <= |xi - x*| < R_k,  arg(xi - x*) in [theta_{j-1}, theta_j)
             R_k = k R / N_r,  theta_j = 2 pi j / N_theta          (partition of Section 4.2)
    f        radial weight: uniform 1 | linear max(0, 1 - r/R) | exponential exp(-beta r / R)

Difference to the paper: (3.3) integrates over V(x*) n U_i, the part of the cell VISIBLE from
x*.  Here the integration domain is building OCCUPANCY (no visibility / line-of-sight test).
The two coincide only in the setting of the paper's Example 4.2 (Omega = union of building
polygons, O = empty, f = 1, R <= minimum inter-building distance).

Coordinates
-----------
Continuous image coordinates: pixel (row i, col j) is the unit square [j, j+1) x [i, i+1),
its centre is (x, y) = (j + 0.5, i + 0.5).  The polar angle is measured counter-clockwise AS
SEEN ON THE IMAGE (y axis pointing down):  theta = atan2(-(y - y*), x - x*)  in [0, 2 pi).

Units
-----
``pixel_area`` is the area of one pixel in the unit you want the result in:
    1.0            -> pixel^2
    1 / R_px^2     -> normalised units (the disc has radius 1, its area is pi)      [default upstream]
    gsd^2          -> m^2, ONLY if the ground sampling distance (m / pixel) is really known.
"""
from __future__ import division, print_function

import math

import numpy as np

TWO_PI = 2.0 * math.pi
ANGLE_EPS = 1e-9          # pixels exactly on a sector boundary go to the upper sector, in every quadrant
WEIGHTS = ('uniform', 'linear', 'exponential')


# --------------------------------------------------------------------------------------
# weight functions and analytic references
# --------------------------------------------------------------------------------------
def weight_value(name, rho, beta=1.0, xp=np):
    """f evaluated at rho = r / R (array of any shape)."""
    if name == 'uniform':
        return xp.ones_like(rho)
    if name == 'linear':
        return xp.clip(1.0 - rho, 0.0, None) if xp is np else (1.0 - rho).clamp_min(0.0)
    if name in ('exponential', 'exp'):
        return xp.exp(-beta * rho)
    raise ValueError("weight_function must be one of {} (got '{}')".format(WEIGHTS, name))


def _radial_primitive(name, r, R, beta):
    """F(r) with F'(r) = f(r) r  (so that INT f(r) r dr = F(r1) - F(r0)), valid for 0 <= r <= R."""
    r = np.asarray(r, dtype=np.float64)
    if name == 'uniform':
        return 0.5 * r ** 2
    if name == 'linear':
        return 0.5 * r ** 2 - r ** 3 / (3.0 * R)
    if name in ('exponential', 'exp'):
        if beta == 0:
            return 0.5 * r ** 2
        a = beta / R
        return -np.exp(-a * r) * (r / a + 1.0 / a ** 2)
    raise ValueError(name)


def ring_edges(n_rings, radius):
    return np.arange(n_rings + 1, dtype=np.float64) * (float(radius) / n_rings)


def cell_areas(n_rings, n_sectors, radius, pixel_area_scale=1.0):
    """Exact area of every ring-sector cell: A = 1/2 (R_k^2 - R_{k-1}^2) dtheta.  -> [N_r, N_theta]"""
    e = ring_edges(n_rings, radius)
    a = 0.5 * (e[1:] ** 2 - e[:-1] ** 2) * (TWO_PI / n_sectors)
    return np.repeat(a[:, None], n_sectors, axis=1) * pixel_area_scale


def analytic_full_mask(n_rings, n_sectors, radius, weight='uniform', beta=1.0, pixel_area_scale=1.0):
    """Exact descriptor of a mask that is 1 everywhere:  dtheta * INT_{R_{k-1}}^{R_k} f(r) r dr."""
    e = ring_edges(n_rings, radius)
    F = _radial_primitive(weight, e, float(radius), beta)
    a = (F[1:] - F[:-1]) * (TWO_PI / n_sectors)
    return np.repeat(a[:, None], n_sectors, axis=1) * pixel_area_scale


def analytic_annular_sector(r0, r1, t0, t1, radius, weight='uniform', beta=1.0):
    """INT_{t0}^{t1} INT_{r0}^{r1} f(r) r dr dtheta   (f uses the descriptor radius ``radius``)."""
    F = _radial_primitive(weight, np.array([r0, r1], dtype=np.float64), float(radius), beta)
    return float((F[1] - F[0]) * (t1 - t0))


def cell_index(i, n_sectors):
    """Paper indexing i = 1..N  ->  (k, j) = (ceil(i / N_theta), ((i-1) mod N_theta) + 1), 1-based."""
    return int(math.ceil(i / float(n_sectors))), ((i - 1) % n_sectors) + 1


# --------------------------------------------------------------------------------------
# Backend A: raster integral (NumPy)
# --------------------------------------------------------------------------------------
def raster_descriptor(mask, anchor_xy, radius, n_rings=3, n_sectors=8, weight='uniform', beta=1.0,
                      valid=None, supersample=1, pixel_area=1.0, theta_offset=0.0):
    """w_{k,j} ~= SUM_p M(p) 1_{U_{k,j}}(p) f(r_p) dA_p.

    mask   : [H, W] binary {0,1} or soft probability in [0,1]
    valid  : optional [H, W] {0,1}; invalid pixels (padding, rotation borders, no-data) contribute
             neither to the integral nor to ``valid_area``
    supersample s: every pixel is split into s x s sub-squares of area dA / s^2; the mask is constant
             inside a pixel, the cell membership and f(r) are evaluated at the sub-square centres.
    returns (w [N_r, N_theta], valid_area [N_r, N_theta])   valid_area = INT_{U n valid} dA (unweighted)
    """
    mask = np.asarray(mask, dtype=np.float64)
    if mask.ndim != 2:
        raise ValueError("mask must be [H, W], got {}".format(mask.shape))
    H, W = mask.shape
    R = float(radius)
    if not (R > 0) or n_rings < 1 or n_sectors < 1 or supersample < 1:
        raise ValueError("radius > 0, n_rings >= 1, n_sectors >= 1, supersample >= 1 required")
    ax, ay = float(anchor_xy[0]), float(anchor_xy[1])
    N = n_rings * n_sectors
    w = np.zeros(N, dtype=np.float64)
    va = np.zeros(N, dtype=np.float64)

    x0, x1 = max(0, int(math.floor(ax - R))), min(W, int(math.ceil(ax + R)) + 1)
    y0, y1 = max(0, int(math.floor(ay - R))), min(H, int(math.ceil(ay + R)) + 1)
    if x1 <= x0 or y1 <= y0:
        return w.reshape(n_rings, n_sectors), va.reshape(n_rings, n_sectors)
    sub = mask[y0:y1, x0:x1]
    v = None if valid is None else np.asarray(valid, dtype=np.float64)[y0:y1, x0:x1]
    m_eff = sub if v is None else sub * v
    xs = np.arange(x0, x1, dtype=np.float64)
    ys = np.arange(y0, y1, dtype=np.float64)
    s = int(supersample)
    dA = float(pixel_area) / (s * s)
    dtheta = TWO_PI / n_sectors
    for oy in (np.arange(s) + 0.5) / s:
        dy = (ys + oy - ay)[:, None]
        for ox in (np.arange(s) + 0.5) / s:
            dx = (xs + ox - ax)[None, :]
            r = np.sqrt(dx * dx + dy * dy)
            inside = r < R
            theta = np.mod(np.arctan2(-dy, dx) - theta_offset, TWO_PI)
            k = np.minimum((r * (n_rings / R)).astype(np.int64), n_rings - 1)
            j = np.floor((theta + ANGLE_EPS) / dtheta).astype(np.int64) % n_sectors
            cell = (k * n_sectors + j).ravel()
            f = weight_value(weight, r / R, beta)
            ins = inside.astype(np.float64)
            w += np.bincount(cell, weights=(m_eff * f * ins).ravel() * dA, minlength=N)
            va += np.bincount(cell, weights=(ins if v is None else ins * v).ravel() * dA, minlength=N)
    return w.reshape(n_rings, n_sectors), va.reshape(n_rings, n_sectors)


# --------------------------------------------------------------------------------------
# Backend B: polygon intersection (Shapely)
# --------------------------------------------------------------------------------------
def _arc(cx, cy, r, t0, t1, n, area_preserving):
    """Points of the arc theta in [t0, t1] (image coordinates, y down).

    A circular arc cannot be represented exactly by a polygon.  With n chords the inscribed
    polygon under-estimates the sector area by the factor sin(d)/d, d = (t1-t0)/n.
    area_preserving=True inflates the chord radius by sqrt(d / sin d) so that the POLYGON AREA of
    every annular sector equals the exact area (the boundary is still an approximation).
    """
    d = (t1 - t0) / n
    rr = r * math.sqrt(d / math.sin(d)) if (area_preserving and d > 0) else r
    t = t0 + d * np.arange(n + 1)
    return np.stack((cx + rr * np.cos(t), cy - rr * np.sin(t)), axis=1)


def ring_sector_polygon(anchor_xy, r0, r1, t0, t1, arc_points=32, area_preserving=True):
    from shapely.geometry import Polygon
    cx, cy = float(anchor_xy[0]), float(anchor_xy[1])
    outer = _arc(cx, cy, r1, t0, t1, arc_points, area_preserving)
    if r0 <= 0:
        if abs((t1 - t0) - TWO_PI) < 1e-12:
            return Polygon(outer[:-1])
        pts = np.vstack((outer, [[cx, cy]]))
    else:
        inner = _arc(cx, cy, r0, t0, t1, arc_points, area_preserving)[::-1]
        if abs((t1 - t0) - TWO_PI) < 1e-12:
            return Polygon(outer[:-1], [inner[:-1]])
        pts = np.vstack((outer, inner))
    return Polygon(pts)


def to_shapely(polygons):
    """list of [n,2] arrays | (exterior, [holes]) tuples | shapely geometries -> one valid geometry."""
    from shapely.geometry import Polygon
    from shapely.geometry.base import BaseGeometry
    from shapely.ops import unary_union
    geoms = []
    for p in polygons:
        if isinstance(p, BaseGeometry):
            g = p
        elif isinstance(p, tuple) and len(p) == 2 and isinstance(p[1], (list, tuple)):
            g = Polygon(np.asarray(p[0], dtype=np.float64), [np.asarray(h, dtype=np.float64) for h in p[1]])
        else:
            arr = np.asarray(p, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[0] < 3:
                continue
            g = Polygon(arr)
        if not g.is_valid:
            g = g.buffer(0)
        if not g.is_empty:
            geoms.append(g)
    if not geoms:
        return Polygon()
    return unary_union(geoms)


def polygon_descriptor(polygons, anchor_xy, radius, n_rings=3, n_sectors=8, weight='uniform', beta=1.0,
                       arc_points=32, radial_quadrature=8, area_preserving=True, pixel_area=1.0,
                       theta_offset=0.0):
    """Descriptor from building POLYGONS (binary occupancy).

    * f = 1      : w_{k,j} = area(B n U_{k,j}), computed by polygon clipping.  Exact for the
                   polygonised cell; the arcs are polygonised (``arc_points`` chords per cell edge,
                   area-preserving by default) -> this is an approximation of the circular cell.
    * f != const : radial quadrature on the intersection.  Every ring is split into
                   ``radial_quadrature`` sub-rings; INT f dA over (B n sub-cell) is approximated by
                   area(B n sub-cell) * f(r_c), r_c = area-centroid radius of the sub-ring
                   (midpoint-type rule, error O(1/Q^2)).
    returns w [N_r, N_theta]
    """
    geom = to_shapely(polygons)
    R = float(radius)
    w = np.zeros((n_rings, n_sectors), dtype=np.float64)
    if geom.is_empty:
        return w
    from shapely.prepared import prep
    from shapely.geometry import Point
    disc = Point(float(anchor_xy[0]), float(anchor_xy[1])).buffer(R * 1.001, 64)
    geom = geom.intersection(disc)
    if geom.is_empty:
        return w
    pgeom = prep(geom)
    edges = ring_edges(n_rings, R)
    dtheta = TWO_PI / n_sectors
    Q = 1 if weight == 'uniform' else int(radial_quadrature)
    for k in range(n_rings):
        sub_edges = np.linspace(edges[k], edges[k + 1], Q + 1)
        for j in range(n_sectors):
            t0 = theta_offset + j * dtheta
            t1 = t0 + dtheta
            acc = 0.0
            for q in range(Q):
                a0, a1 = sub_edges[q], sub_edges[q + 1]
                cell = ring_sector_polygon(anchor_xy, a0, a1, t0, t1, arc_points, area_preserving)
                if not pgeom.intersects(cell):
                    continue
                area = geom.intersection(cell).area
                if area <= 0:
                    continue
                if weight == 'uniform':
                    fval = 1.0
                else:
                    rc = (2.0 / 3.0) * (a1 ** 3 - a0 ** 3) / (a1 ** 2 - a0 ** 2)
                    fval = float(weight_value(weight, np.array(rc / R), beta))
                acc += area * fval
            w[k, j] = acc
    return w * float(pixel_area)


# --------------------------------------------------------------------------------------
# normalisation
# --------------------------------------------------------------------------------------
def normalize_descriptor(w, mode='raw', cell_area=None, eps=1e-12):
    """raw          : the integrals themselves (what the paper's W(x*) is)
       cell_average : w_i / m(U_i)   (cell average, cf. Definition 5.2 -- NOT the paper's raw vector)
       l2           : w / ||w||_2 over the whole vector
    Works on [..., N_r, N_theta]."""
    w = np.asarray(w, dtype=np.float64)
    if mode == 'raw':
        return w
    if mode == 'cell_average':
        if cell_area is None:
            raise ValueError("cell_average needs cell_area")
        return w / np.maximum(np.asarray(cell_area, dtype=np.float64), eps)
    if mode == 'l2':
        n = np.sqrt((w ** 2).sum(axis=(-2, -1), keepdims=True))
        return w / np.maximum(n, eps)
    raise ValueError("normalization must be raw | cell_average | l2")


def resolve_radius(radius, radius_mode, image_hw, gsd=None):
    """-> (radius in pixels, pixel_area in output units, unit name)."""
    H, W = image_hw
    if radius_mode == 'normalized':
        r_px = float(radius) * min(H, W) / 2.0
        return r_px, 1.0 / (r_px * r_px), 'normalized (R = 1)'
    if radius_mode == 'pixel':
        return float(radius), 1.0, 'pixel^2'
    if radius_mode == 'metric':
        if not gsd or gsd <= 0:
            raise ValueError("radius_mode=metric needs a real ground sampling distance (geometry.gsd, m/pixel). "
                             "Without calibration use radius_mode=normalized and do not call the result m^2.")
        return float(radius) / float(gsd), float(gsd) ** 2, 'm^2'
    raise ValueError("radius_mode must be normalized | pixel | metric")
