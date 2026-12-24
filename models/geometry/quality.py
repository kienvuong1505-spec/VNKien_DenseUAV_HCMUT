# -*- coding: utf-8 -*-
"""Image / mask quality signals and the geometry reliability used by the adaptive fusion (NumPy).

Every number here is a HEURISTIC.  The thresholds below are starting points and must be chosen on
a validation split, never on test labels.

Two different things are kept apart on purpose:
* image quality   (blur, exposure)                         -> the mask is probably wrong
* geometry support (how much building evidence there is)   -> the descriptor carries little
  information even if the image is perfectly sharp.  A scene with few buildings is a VALID scene;
  it only means the geometry branch should stay quiet there (alpha_eff -> 1), not that the image
  is bad.
"""
from __future__ import division, print_function

import cv2
import numpy as np

DEFAULTS = dict(
    blur_lo=20.0, blur_hi=80.0,              # variance of Laplacian (on the standardised grey view)
    conf_lo=0.55, conf_hi=0.80,              # segmentation confidence mean |2p - 1|
    building_lo=0.01, building_hi=0.05,      # building ratio below lo -> no geometry support
    building_max_lo=0.90, building_max_hi=0.98,   # mask covering (almost) everything is not informative
    valid_lo=0.60, valid_hi=0.90,            # share of valid pixels
    fallback_reliability=0.5,                # anchor fell back to the image centre
    unvalidated_cap=1.0,                     # cap applied when the segmenter is not validated
)


def smoothstep(x, lo, hi):
    if hi <= lo:
        return float(x >= hi)
    t = min(1.0, max(0.0, (float(x) - lo) / (hi - lo)))
    return t * t * (3.0 - 2.0 * t)


def laplacian_variance(gray):
    """Variance of the Laplacian (higher = sharper).  Only meaningful when compared at the same
    resolution and for similar content; it is a reference signal, not an absolute blur measure."""
    g = np.asarray(gray)
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g.astype(np.float64), cv2.CV_64F, ksize=3).var())


def mask_signals(prob, binary, valid=None):
    """segmentation confidence, entropy, building ratio, invalid ratio (all in [0, 1])."""
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-6, 1 - 1e-6)
    b = np.asarray(binary) > 0
    v = np.ones(p.shape, dtype=bool) if valid is None else (np.asarray(valid) > 0)
    n = max(1, int(v.sum()))
    ent = -(p * np.log(p) + (1 - p) * np.log(1 - p)) / np.log(2.0)
    return dict(seg_confidence=float(np.abs(2 * p - 1)[v].sum() / n),
                entropy=float(ent[v].sum() / n),
                building_ratio=float((b & v).sum() / n),
                invalid_ratio=float(1.0 - v.mean()))


def geometry_reliability(signals, cfg=None, return_parts=False):
    """signals: dict with (any of) lap_var, seg_confidence, building_ratio, invalid_ratio,
    n_polygons, anchor_fallback, validated.   -> reliability in [0, 1] (product of soft gates).

    0 -> ignore the geometry branch (pure ViT);  1 -> trust it as much as alpha allows.
    """
    c = dict(DEFAULTS)
    c.update(cfg or {})
    parts = {}
    if signals.get('lap_var') is not None:
        parts['blur'] = smoothstep(signals['lap_var'], c['blur_lo'], c['blur_hi'])
    if signals.get('seg_confidence') is not None:
        parts['seg_confidence'] = smoothstep(signals['seg_confidence'], c['conf_lo'], c['conf_hi'])
    if signals.get('building_ratio') is not None:
        br = signals['building_ratio']
        parts['building_support'] = smoothstep(br, c['building_lo'], c['building_hi']) * \
            (1.0 - smoothstep(br, c['building_max_lo'], c['building_max_hi']))
    if signals.get('invalid_ratio') is not None:
        parts['valid_area'] = smoothstep(1.0 - signals['invalid_ratio'], c['valid_lo'], c['valid_hi'])
    if signals.get('n_polygons') is not None:
        parts['has_polygon'] = 1.0 if signals['n_polygons'] >= 1 else 0.0
    if signals.get('anchor_fallback'):
        parts['anchor'] = float(c['fallback_reliability'])
    rel = 1.0
    for v in parts.values():
        rel *= float(v)
    if signals.get('validated') is False:
        rel = min(rel, float(c['unvalidated_cap']))
    rel = float(min(1.0, max(0.0, rel)))
    return (rel, parts) if return_parts else rel


# --------------------------------------------------------------------------------------
# degradations used by the robustness tests (never applied to the stored data)
# --------------------------------------------------------------------------------------
def degrade_image(img_bgr, kind, strength, rng=None):
    """gaussian_blur (sigma), motion_blur (kernel length px), brightness (gain), noise (std in 0..255)."""
    img = np.asarray(img_bgr)
    if kind == 'gaussian_blur':
        return cv2.GaussianBlur(img, (0, 0), float(strength))
    if kind == 'motion_blur':
        k = max(3, int(strength) | 1)
        ker = np.zeros((k, k), dtype=np.float32)
        ker[k // 2, :] = 1.0 / k
        return cv2.filter2D(img, -1, ker)
    if kind == 'brightness':
        return np.clip(img.astype(np.float32) * float(strength), 0, 255).astype(np.uint8)
    if kind == 'noise':
        rng = rng or np.random.default_rng(0)
        return np.clip(img.astype(np.float32) + rng.normal(0, float(strength), img.shape), 0, 255).astype(np.uint8)
    raise ValueError("unknown degradation '{}'".format(kind))


def degrade_mask(prob, kind, strength, rng=None):
    """Segmentation noise for robustness tests: 'flip' (fraction of pixels), 'erode'/'dilate' (px),
    'drop' (probability of removing each connected component)."""
    rng = rng or np.random.default_rng(0)
    p = np.asarray(prob, dtype=np.float32).copy()
    b = (p >= 0.5).astype(np.uint8)
    if kind == 'flip':
        f = rng.random(p.shape) < float(strength)
        p[f] = 1.0 - p[f]
        return p
    if kind in ('erode', 'dilate'):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(strength) + 1,) * 2)
        b = cv2.erode(b, k) if kind == 'erode' else cv2.dilate(b, k)
        return b.astype(np.float32)
    if kind == 'drop':
        n, lab = cv2.connectedComponents(b)
        keep = np.ones(n, dtype=bool)
        keep[1:] = rng.random(n - 1) >= float(strength)
        return (keep[lab] & (lab > 0)).astype(np.float32)
    raise ValueError("unknown mask degradation '{}'".format(kind))
