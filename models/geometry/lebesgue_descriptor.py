# -*- coding: utf-8 -*-
"""LebesgueBuildingDescriptor: batched ring-sector Lebesgue integral of a building mask (torch).

The descriptor is COMPUTED (a Riemann sum of the integral defined in lebesgue_core.py); it has no
learnable parameter, no MLP and no attention pooling.  Same conventions as lebesgue_core.py.

    desc = LebesgueBuildingDescriptor(num_rings=3, num_sectors=8, radius=0.9, radius_mode='normalized',
                                      weight_function='linear', normalization='raw')
    out  = desc(mask, anchors)            # mask [B,1,H,W] or [B,H,W], anchors [B,A,2] (x, y) pixels
    out['descriptor']   [B, A, N_r, N_theta]   (normalised as configured)
    out['raw']          [B, A, N_r, N_theta]   raw integrals, in the units of out['unit']
    out['valid_frac']   [B, A, N_r, N_theta]   fraction of every cell that lies on valid pixels
    out['radius_px']    [B]

Differentiability: the integral is linear in the mask values, so d w / d M exists (soft masks).
It is piecewise constant in the anchor position and in the cell boundaries (hard indicators), so
there is NO useful gradient w.r.t. x*, R or the partition, and none through contour extraction /
argmin vertex selection, which happen outside this module.
"""
from __future__ import division, print_function

import math

import torch
import torch.nn as nn

from .lebesgue_core import (TWO_PI, ANGLE_EPS, WEIGHTS, weight_value, cell_areas, analytic_full_mask,
                            resolve_radius)


def raster_descriptor_torch(mask, anchors, radius_px, n_rings=3, n_sectors=8, weight='uniform', beta=1.0,
                            valid=None, supersample=1, pixel_area=1.0, theta_offset=0.0, dtype=None):
    """Vectorised over batch, anchors and pixels (the only Python loop is over the s*s sub-samples).

    mask      : [B, H, W] float (binary or soft)
    anchors   : [B, A, 2] (x, y) continuous pixel coordinates
    radius_px : float | [B] | [B, A]
    pixel_area: float | [B] | [B, A]   area of one pixel in the output unit
    valid     : optional [B, H, W]
    returns (w [B, A, N_r, N_theta], valid_area [B, A, N_r, N_theta])
    """
    if mask.dim() == 4:
        mask = mask[:, 0]
    if valid is not None and valid.dim() == 4:
        valid = valid[:, 0]
    dtype = dtype or (mask.dtype if mask.dtype in (torch.float32, torch.float64) else torch.float32)
    dev = mask.device
    mask = mask.to(dtype)
    B, H, W = mask.shape
    anchors = anchors.to(device=dev, dtype=dtype)
    if anchors.dim() != 3 or anchors.size(0) != B or anchors.size(-1) != 2:
        raise ValueError("anchors must be [B, A, 2], got {}".format(tuple(anchors.shape)))
    A = anchors.size(1)
    N = n_rings * n_sectors

    def _ba(x):
        x = torch.as_tensor(x, dtype=dtype, device=dev)
        if x.dim() == 0:
            return x.expand(B, A)
        if x.dim() == 1:
            return x[:, None].expand(B, A)
        return x
    R = _ba(radius_px)
    pa = _ba(pixel_area)
    if bool((R <= 0).any()):
        raise ValueError("radius must be > 0")

    m_eff = mask if valid is None else mask * valid.to(dtype)
    v = None if valid is None else valid.to(dtype)
    # Use float64 for spatial coordinates (dx, dy, r, theta) so that pixels lying
    # on exact sector/ring boundaries (e.g. diagonal theta = pi/4) are binned identically
    # to the NumPy reference on both CPU and CUDA.
    coord_dtype = torch.float64
    xs = torch.arange(W, device=dev, dtype=coord_dtype)
    ys = torch.arange(H, device=dev, dtype=coord_dtype)
    ax = anchors[..., 0].to(coord_dtype)[:, :, None, None]
    ay = anchors[..., 1].to(coord_dtype)[:, :, None, None]
    Rv = R.to(coord_dtype)[:, :, None, None]
    w = torch.zeros(B, A, N, device=dev, dtype=dtype)
    va = torch.zeros(B, A, N, device=dev, dtype=dtype)
    s = int(supersample)
    dtheta = TWO_PI / n_sectors
    offs = [(i + 0.5) / s for i in range(s)]
    m_flat = m_eff[:, None].expand(B, A, H, W)
    for oy in offs:
        dy = (ys + oy)[None, None, :, None] - ay                    # [B, A, H, 1]
        for ox in offs:
            dx = (xs + ox)[None, None, None, :] - ax                # [B, A, 1, W]
            r = torch.sqrt(dx * dx + dy * dy)                       # [B, A, H, W]
            inside = (r < Rv).to(dtype)
            theta = torch.remainder(torch.atan2(-dy, dx) - theta_offset, TWO_PI).expand(B, A, H, W)
            k = torch.clamp((r * (n_rings / Rv)).long(), max=n_rings - 1)
            j = torch.remainder(torch.floor((theta + ANGLE_EPS) / dtheta).long(), n_sectors)
            cell = (k * n_sectors + j).reshape(B, A, H * W)
            f = weight_value(weight, (r / Rv).to(dtype), beta, xp=torch)
            w.scatter_add_(2, cell, (m_flat * f * inside).reshape(B, A, H * W))
            vin = inside if v is None else inside * v[:, None]
            va.scatter_add_(2, cell, vin.reshape(B, A, H * W))
    scale = (pa / (s * s))[:, :, None]
    return (w * scale).reshape(B, A, n_rings, n_sectors), (va * scale).reshape(B, A, n_rings, n_sectors)


class LebesgueBuildingDescriptor(nn.Module):
    """Ring-sector Lebesgue descriptor of a building mask (parameter-free)."""

    def __init__(self, num_rings=3, num_sectors=8, radius=0.9, radius_mode='normalized',
                 weight_function='linear', beta=1.0, normalization='raw', supersample=2, gsd=None,
                 theta_offset=0.0, backend='raster', chunk_size=64, **unused):
        super(LebesgueBuildingDescriptor, self).__init__()
        if weight_function == 'exp':
            weight_function = 'exponential'
        if weight_function not in WEIGHTS:
            raise ValueError("weight_function must be one of {}".format(WEIGHTS))
        if normalization not in ('raw', 'cell_average', 'l2'):
            raise ValueError("normalization must be raw | cell_average | l2")
        if backend not in ('raster', 'polygon'):
            raise ValueError("backend must be raster | polygon")
        self.num_rings = int(num_rings)
        self.num_sectors = int(num_sectors)
        self.radius = float(radius)
        self.radius_mode = radius_mode
        self.weight_function = weight_function
        self.beta = float(beta)
        self.normalization = normalization
        self.supersample = int(supersample)
        self.gsd = gsd
        self.theta_offset = float(theta_offset)
        self.backend = backend
        self.chunk_size = int(chunk_size)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_config(cls, cfg=None, **overrides):
        cfg = dict(cfg or {})
        cfg.update(overrides)
        keys = ('num_rings', 'num_sectors', 'radius', 'radius_mode', 'weight_function', 'beta',
                'normalization', 'supersample', 'gsd', 'theta_offset', 'backend', 'chunk_size')
        return cls(**{k: cfg[k] for k in keys if k in cfg and cfg[k] is not None})

    @property
    def dim(self):
        return self.num_rings * self.num_sectors

    def extra_repr(self):
        return ("rings={}, sectors={}, radius={} ({}), f={}{}, norm={}, supersample={}, backend={}".format(
            self.num_rings, self.num_sectors, self.radius, self.radius_mode, self.weight_function,
            '(beta={})'.format(self.beta) if self.weight_function == 'exponential' else '',
            self.normalization, self.supersample, self.backend))

    # ------------------------------------------------------------------ references
    def radius_pixels(self, image_hw):
        return resolve_radius(self.radius, self.radius_mode, image_hw, self.gsd)

    def cell_area(self, image_hw):
        r_px, pa, _ = self.radius_pixels(image_hw)
        return cell_areas(self.num_rings, self.num_sectors, r_px, pa)

    def full_mask_reference(self, image_hw):
        r_px, pa, _ = self.radius_pixels(image_hw)
        return analytic_full_mask(self.num_rings, self.num_sectors, r_px, self.weight_function, self.beta, pa)

    # ------------------------------------------------------------------ forward
    def forward(self, mask, anchors=None, valid=None, radius_scale=1.0, dtype=None):
        """mask [B,1,H,W] | [B,H,W]; anchors [B,A,2] (default: image centre); valid optional mask."""
        if mask.dim() == 4:
            mask = mask[:, 0]
        B, H, W = mask.shape
        if anchors is None:
            anchors = mask.new_tensor([W / 2.0, H / 2.0], dtype=torch.float32).view(1, 1, 2).expand(B, 1, 2)
        r_px, pa, unit = self.radius_pixels((H, W))
        r_px = r_px * float(radius_scale)
        if self.radius_mode == 'normalized':
            pa = 1.0 / (r_px * r_px)
        raws, vas = [], []
        for b0 in range(0, B, self.chunk_size):
            sl = slice(b0, b0 + self.chunk_size)
            w, va = raster_descriptor_torch(
                mask[sl], anchors[sl], r_px, self.num_rings, self.num_sectors, self.weight_function,
                self.beta, valid=None if valid is None else valid[sl], supersample=self.supersample,
                pixel_area=pa, theta_offset=self.theta_offset, dtype=dtype)
            raws.append(w)
            vas.append(va)
        raw = torch.cat(raws, 0)
        va = torch.cat(vas, 0)
        ca = torch.as_tensor(cell_areas(self.num_rings, self.num_sectors, r_px, pa), dtype=raw.dtype,
                             device=raw.device)
        valid_frac = (va / ca).clamp(0.0, 1.0)
        desc = self.normalize(raw, ca)
        return dict(descriptor=desc, raw=raw, valid_frac=valid_frac, cell_area=ca,
                    radius_px=torch.full((B,), r_px, dtype=raw.dtype, device=raw.device), unit=unit)

    def normalize(self, raw, cell_area):
        if self.normalization == 'raw':
            return raw
        if self.normalization == 'cell_average':
            return raw / cell_area.clamp_min(1e-12)
        n = raw.pow(2).sum(dim=(-2, -1), keepdim=True).sqrt()
        return raw / n.clamp_min(1e-12)

    # ------------------------------------------------------------------ polygon backend (CPU)
    def from_polygons(self, polygons, anchor_xy, image_hw, arc_points=32, radial_quadrature=8,
                      radius_scale=1.0):
        """Backend B (Shapely) for ONE image / ONE anchor -> numpy [N_r, N_theta] raw integrals."""
        from .lebesgue_core import polygon_descriptor
        r_px, pa, _ = self.radius_pixels(image_hw)
        r_px *= float(radius_scale)
        if self.radius_mode == 'normalized':
            pa = 1.0 / (r_px * r_px)
        return polygon_descriptor(polygons, anchor_xy, r_px, self.num_rings, self.num_sectors,
                                  self.weight_function, self.beta, arc_points=arc_points,
                                  radial_quadrature=radial_quadrature, pixel_area=pa,
                                  theta_offset=self.theta_offset)


# --------------------------------------------------------------------------------------
# multi-weight fine histogram (one pass over the pixels -> many descriptor configurations)
# --------------------------------------------------------------------------------------
def raster_fine_histogram_torch(mask, anchors, radius_px, fine_rings=12, fine_sectors=16,
                                weights=(('uniform', 1.0), ('linear', 1.0), ('exponential', 1.0)),
                                valid=None, supersample=1, pixel_area=1.0, theta_offset=0.0, dtype=None):
    """Same Riemann sum as ``raster_descriptor_torch`` on a FINE ring-sector grid, for several weight
    functions at once.  Any coarser partition whose ring/sector boundaries are a subset of the fine
    ones (N_r | fine_rings, N_theta | fine_sectors) is obtained EXACTLY by summing fine cells
    (``coarsen``), because every pixel sample falls in exactly one fine cell and the weight f(r) is
    applied per sample before binning.

    returns (hist [B, A, n_weights, fine_rings, fine_sectors], valid_area [B, A, fine_rings, fine_sectors])
    """
    if mask.dim() == 4:
        mask = mask[:, 0]
    if valid is not None and valid.dim() == 4:
        valid = valid[:, 0]
    dtype = dtype or torch.float32
    dev = mask.device
    mask = mask.to(dtype)
    B, H, W = mask.shape
    anchors = anchors.to(device=dev, dtype=dtype)
    A = anchors.size(1)
    N = fine_rings * fine_sectors

    def _ba(x):
        x = torch.as_tensor(x, dtype=dtype, device=dev)
        if x.dim() == 0:
            return x.expand(B, A)
        if x.dim() == 1:
            return x[:, None].expand(B, A)
        return x
    R = _ba(radius_px)
    pa = _ba(pixel_area)
    m_eff = mask if valid is None else mask * valid.to(dtype)
    v = None if valid is None else valid.to(dtype)
    coord_dtype = torch.float64
    xs = torch.arange(W, device=dev, dtype=coord_dtype)
    ys = torch.arange(H, device=dev, dtype=coord_dtype)
    ax = anchors[..., 0].to(coord_dtype)[:, :, None, None]
    ay = anchors[..., 1].to(coord_dtype)[:, :, None, None]
    Rv = R.to(coord_dtype)[:, :, None, None]
    hist = torch.zeros(B, A, len(weights), N, device=dev, dtype=dtype)
    va = torch.zeros(B, A, N, device=dev, dtype=dtype)
    s = int(supersample)
    dtheta = TWO_PI / fine_sectors
    offs = [(i + 0.5) / s for i in range(s)]
    m_b = m_eff[:, None]
    for oy in offs:
        dy = (ys + oy)[None, None, :, None] - ay
        for ox in offs:
            dx = (xs + ox)[None, None, None, :] - ax
            r = torch.sqrt(dx * dx + dy * dy)
            inside = (r < Rv).to(dtype)
            theta = torch.remainder(torch.atan2(-dy, dx) - theta_offset, TWO_PI).expand(B, A, H, W)
            k = torch.clamp((r * (fine_rings / Rv)).long(), max=fine_rings - 1)
            j = torch.remainder(torch.floor((theta + ANGLE_EPS) / dtheta).long(), fine_sectors)
            cell = (k * fine_sectors + j).reshape(B, A, H * W)
            base = m_b * inside
            rho = (r / Rv).to(dtype)
            for wi, (name, beta) in enumerate(weights):
                f = weight_value(name, rho, beta, xp=torch)
                hist[:, :, wi].scatter_add_(2, cell, (base * f).reshape(B, A, H * W))
            vin = inside if v is None else inside * v[:, None]
            va.scatter_add_(2, cell, vin.expand(B, A, H, W).reshape(B, A, H * W))
    scale = (pa / (s * s))
    hist = hist * scale[:, :, None, None]
    va = va * scale[:, :, None]
    return hist.reshape(B, A, len(weights), fine_rings, fine_sectors), va.reshape(B, A, fine_rings, fine_sectors)


def coarsen(x, n_rings, n_sectors):
    """Sum a fine [..., F_r, F_theta] grid into [..., N_r, N_theta] (N_r | F_r and N_theta | F_theta).
    Works for torch tensors and numpy arrays."""
    fr, ft = x.shape[-2], x.shape[-1]
    if fr % n_rings or ft % n_sectors:
        raise ValueError("fine grid {}x{} cannot be coarsened to {}x{}".format(fr, ft, n_rings, n_sectors))
    lead = tuple(x.shape[:-2])
    y = x.reshape(lead + (n_rings, fr // n_rings, n_sectors, ft // n_sectors))
    return y.sum(-1).sum(-2)
