# -*- coding: utf-8 -*-
"""Rotation matching of ring-sector descriptors (NumPy; runs on CPU).

    s_L(q, g) = max_t cos( W_q, Roll_t(W_g) )

A descriptor is [..., N_r, N_theta]; the LAST axis is the angular one.  ``Roll_t`` shifts along
that axis only -- the radial axis is never touched:

    Roll_t(W)[k, j] = W[k, (j - t) mod N_theta]          (== np.roll(W, t, axis=-1))

With theta measured counter-clockwise on the image, rotating the IMAGE CONTENT counter-clockwise by
t sectors (t * 360 / N_theta degrees) turns W into Roll_t(W).  So the arg-max t says: "the query is
the gallery rotated counter-clockwise by t sectors".

No heading ground truth is used.  If a real heading is available at inference time (IMU /
metadata) pass ``fixed_shift`` to skip the search.

modes
    none            t = 0
    circular_shift  integer t in {0 .. N_theta-1}
    interpolated    fractional t: band-limited (Fourier) interpolation of the circular correlation,
                    ``upsample`` sub-steps per sector.  This is an interpolation of the DESCRIPTOR,
                    not a re-integration of the rotated mask; for the latter use
                    ``rotate_mask`` + the raster integral (see ``refine_by_mask_rotation``).

Invalid cells (outside the frame, rotation borders, no-data) are handled with ``q_valid`` /
``g_valid`` masks: only cells valid in BOTH descriptors after the shift enter the cosine, so black
borders are never read as "no building".
"""
from __future__ import division, print_function

import cv2
import numpy as np

MODES = ('none', 'circular_shift', 'interpolated')


def roll_sectors(w, t):
    """Roll_t along the angular axis (last axis)."""
    return np.roll(w, int(t), axis=-1)


def circular_correlation(q, g):
    """c[..., t] = SUM_k SUM_j q[k, j] * g[k, (j - t) mod N_theta]   for t = 0..N_theta-1 (FFT)."""
    n_t = q.shape[-1]
    Q = np.fft.rfft(q, axis=-1)
    G = np.fft.rfft(g, axis=-1)
    return np.fft.irfft(Q * np.conj(G), n=n_t, axis=-1).sum(axis=-2)


def _upsampled_correlation(q, g, upsample):
    n_t = q.shape[-1]
    C = (np.fft.rfft(q, axis=-1) * np.conj(np.fft.rfft(g, axis=-1))).sum(axis=-2)
    if n_t % 2 == 0:
        C = C.copy()
        C[..., -1] *= 0.5                       # split the Nyquist bin before zero padding
    m = n_t * upsample
    pad = np.zeros(C.shape[:-1] + (m // 2 + 1,), dtype=C.dtype)
    pad[..., :C.shape[-1]] = C
    return np.fft.irfft(pad, n=m, axis=-1) * upsample


def rotation_match(q, g, mode='circular_shift', q_valid=None, g_valid=None, upsample=8, fixed_shift=None,
                   min_overlap=0.5, eps=1e-12):
    """Cosine similarity maximised over the angular shift.

    q, g      : [..., N_r, N_theta] (broadcastable against each other)
    *_valid   : optional boolean / {0,1} arrays of the same shapes (cell is usable)
    min_overlap: with masks, shifts where fewer than this fraction of the cells are jointly valid
                 are not considered.
    returns (score [...], shift [...])   shift in sectors (float; fractional for 'interpolated')
    """
    if mode not in MODES:
        raise ValueError("rotation_mode must be one of {}".format(MODES))
    q = np.asarray(q, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    n_r, n_t = q.shape[-2], q.shape[-1]
    masked = q_valid is not None or g_valid is not None
    if masked:
        mq = np.ones_like(q) if q_valid is None else np.asarray(q_valid, dtype=np.float64)
        mg = np.ones_like(g) if g_valid is None else np.asarray(g_valid, dtype=np.float64)
        q = q * mq
        g = g * mg

    if mode == 'interpolated' and fixed_shift is None:
        c = _upsampled_correlation(q, g, int(upsample))
        nq = np.sqrt((q ** 2).sum(axis=(-2, -1)))
        ng = np.sqrt((g ** 2).sum(axis=(-2, -1)))
        score_all = c / np.maximum(nq * ng, eps)[..., None]
        idx = score_all.argmax(axis=-1)
        score = np.take_along_axis(score_all, idx[..., None], axis=-1)[..., 0]
        return np.clip(score, -1.0, 1.0), idx / float(upsample)

    if masked:
        num = circular_correlation(q, g)
        den_q = circular_correlation(q * q, mg)          # SUM mq q^2 * Roll_t(mg)
        den_g = circular_correlation(mq, g * g)          # SUM mq * Roll_t(mg g^2)
        overlap = circular_correlation(mq, mg) / float(n_r * n_t)
        denom = np.sqrt(np.maximum(den_q * den_g, 0.0))
        score_all = np.where(denom > eps, num / np.maximum(denom, eps), 0.0)
        score_all = np.where(overlap >= min_overlap - 1e-9, score_all, -1.0)
    else:
        num = circular_correlation(q, g)
        nq = np.sqrt((q ** 2).sum(axis=(-2, -1)))
        ng = np.sqrt((g ** 2).sum(axis=(-2, -1)))
        score_all = num / np.maximum(nq * ng, eps)[..., None]

    if mode == 'none' or fixed_shift is not None:
        t = 0 if fixed_shift is None else int(round(fixed_shift)) % n_t
        score = score_all[..., t]
        return np.clip(score, -1.0, 1.0), np.full(score.shape, float(t))
    idx = score_all.argmax(axis=-1)
    score = np.take_along_axis(score_all, idx[..., None], axis=-1)[..., 0]
    return np.clip(score, -1.0, 1.0), idx.astype(np.float64)


def rotation_match_curve(q, g, mode='circular_shift', q_valid=None, g_valid=None, upsample=8,
                         fixed_shift=None, min_overlap=0.5, eps=1e-12):
    """Return full angular cosine curve (score_all [..., T], shifts_in_sectors [T]) before argmax over t.
    Used by consistent multi-anchor voting so all anchors share the same global rotation shift t."""
    if mode not in MODES:
        raise ValueError("rotation_mode must be one of {}".format(MODES))
    q = np.asarray(q, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    n_r, n_t = q.shape[-2], q.shape[-1]
    masked = q_valid is not None or g_valid is not None
    if masked:
        mq = np.ones_like(q) if q_valid is None else np.asarray(q_valid, dtype=np.float64)
        mg = np.ones_like(g) if g_valid is None else np.asarray(g_valid, dtype=np.float64)
        q = q * mq
        g = g * mg

    if mode == 'interpolated' and fixed_shift is None:
        u = int(upsample)
        c = _upsampled_correlation(q, g, u)
        nq = np.sqrt((q ** 2).sum(axis=(-2, -1)))
        ng = np.sqrt((g ** 2).sum(axis=(-2, -1)))
        score_all = c / np.maximum(nq * ng, eps)[..., None]
        t_vals = np.arange(n_t * u, dtype=np.float64) / float(u)
        return np.clip(score_all, -1.0, 1.0), t_vals

    if masked:
        num = circular_correlation(q, g)
        den_q = circular_correlation(q * q, mg)
        den_g = circular_correlation(mq, g * g)
        overlap = circular_correlation(mq, mg) / float(n_r * n_t)
        denom = np.sqrt(np.maximum(den_q * den_g, 0.0))
        score_all = np.where(denom > eps, num / np.maximum(denom, eps), 0.0)
        score_all = np.where(overlap >= min_overlap - 1e-9, score_all, -1.0)
    else:
        num = circular_correlation(q, g)
        nq = np.sqrt((q ** 2).sum(axis=(-2, -1)))
        ng = np.sqrt((g ** 2).sum(axis=(-2, -1)))
        score_all = num / np.maximum(nq * ng, eps)[..., None]

    if mode == 'none' or fixed_shift is not None:
        t = 0 if fixed_shift is None else int(round(fixed_shift)) % n_t
        return np.clip(score_all[..., t:t + 1], -1.0, 1.0), np.array([float(t)], dtype=np.float64)
    return np.clip(score_all, -1.0, 1.0), np.arange(n_t, dtype=np.float64)


def shift_to_degrees(shift, n_sectors):
    return np.asarray(shift, dtype=np.float64) * (360.0 / n_sectors)


def heading_to_shift(heading_deg, n_sectors):
    """Counter-clockwise rotation (degrees) of the query w.r.t. the gallery -> shift in sectors."""
    return (float(heading_deg) % 360.0) / (360.0 / n_sectors)


# --------------------------------------------------------------------------------------
# rotating the MASK (with a validity mask, so that borders are not read as background)
# --------------------------------------------------------------------------------------
def rotate_mask(mask, angle_deg, center_xy=None, valid=None, interpolation=cv2.INTER_LINEAR):
    """Rotate the mask content counter-clockwise (as seen on the image) by ``angle_deg`` around
    ``center_xy`` (continuous coordinates).  Returns (rotated mask, rotated validity mask).

    Pixels that come from outside the frame are marked INVALID (valid = 0) instead of being filled
    with zeros that would be mistaken for "no building".
    """
    mask = np.asarray(mask, dtype=np.float32)
    H, W = mask.shape
    if center_xy is None:
        center_xy = (W / 2.0, H / 2.0)
    c = (float(center_xy[0]) - 0.5, float(center_xy[1]) - 0.5)        # cv2 uses pixel-centre indices
    M = cv2.getRotationMatrix2D(c, float(angle_deg), 1.0)
    rot = cv2.warpAffine(mask, M, (W, H), flags=interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    v_in = np.ones((H, W), dtype=np.float32) if valid is None else np.asarray(valid, dtype=np.float32)
    v = cv2.warpAffine(v_in, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rot, (v > 0.999).astype(np.float32)


def refine_by_mask_rotation(q_mask, q_anchor, g_desc, coarse_shift, n_rings, n_sectors, radius_px,
                            weight='uniform', beta=1.0, q_valid=None, search_deg=None, steps=5,
                            supersample=1, pixel_area=1.0):
    """Exact (re-integrated) alignment for ONE pair: rotate the query mask BACK by candidate angles
    around its anchor, recompute the raster integral with the validity mask, keep the best cosine.
    Slower than descriptor interpolation; meant for a final Top-K or for analysis.
    returns (best score, best angle in degrees)"""
    from .lebesgue_core import raster_descriptor
    sector = 360.0 / n_sectors
    base = float(coarse_shift) * sector
    half = sector / 2.0 if search_deg is None else float(search_deg)
    best = (-1.0, base)
    for a in np.linspace(base - half, base + half, int(steps)):
        rot, v = rotate_mask(q_mask, -a, q_anchor, q_valid)
        w, va = raster_descriptor(rot, q_anchor, radius_px, n_rings, n_sectors, weight, beta, valid=v,
                                  supersample=supersample, pixel_area=pixel_area)
        from .lebesgue_core import cell_areas
        ok = (va / cell_areas(n_rings, n_sectors, radius_px, pixel_area)) >= 0.5
        s, _ = rotation_match(w, g_desc, mode='none', q_valid=ok)
        if float(s) > best[0]:
            best = (float(s), float(a))
    return best

