# -*- coding: utf-8 -*-
"""Geometry similarity s_L between one query and K gallery candidates (NumPy, CPU).

    s_L(q, g) = max over (query anchor a, gallery anchor b, gallery radius scale s, shift t) of
                cos( W_q^a , Roll_t( W_g^{b,s} ) ) * position_penalty(a, b, t, s)

* anchors per mode: image_center -> slot 0; nearest_vertex -> slot 1; multi_anchor -> slots 1..M
  (slot 0 when the image has no reliable vertex = fallback, counted in the fallback rate).
* position_penalty (multi_anchor only, optional): if the UAV frame and the satellite tile look at
  (about) the same ground point, the same physical corner must sit at (about) the same offset from
  the image centre once the rotation t and the scale s are undone:
        o_q ~= Rot(alpha_t) o_g / s        penalty = exp(-||o_q - Rot(alpha_t) o_g / s||^2 / (2 sigma^2))
  It discourages matching two different corners that merely have similar local shape.
  sigma is in units of half the image side; position_sigma = 0 switches it off.
* nothing here uses labels, GPS or heading.
"""
from __future__ import division, print_function

import math

import numpy as np

from .rotation_alignment import rotation_match, rotation_match_curve

ANCHOR_MODES = ('image_center', 'nearest_vertex', 'multi_anchor', 'consistent_multi')
MULTI_AGG_MODES = ('mean', 'conf_mean', 'sym_mean', 'top2_mean')


def anchor_slot_mask(anchor_used, mode):
    """anchor_used [n, A] bool -> (use [n, A] bool, fallback [n] bool)."""
    used = np.asarray(anchor_used, dtype=bool)
    n, A = used.shape
    use = np.zeros((n, A), dtype=bool)
    if mode == 'image_center':
        use[:, 0] = True
        return use, np.zeros(n, dtype=bool)
    has_vertex = used[:, 1:].any(axis=1) if A > 1 else np.zeros(n, dtype=bool)
    if mode == 'nearest_vertex':
        use[has_vertex, 1] = True
    elif mode in ('multi_anchor', 'consistent_multi'):
        use[:, 1:] = used[:, 1:]
    else:
        raise ValueError("anchor_mode must be one of {}".format(ANCHOR_MODES))
    use[~has_vertex, 0] = True                      # fallback: image centre
    return use, ~has_vertex


class GeometryMatcher(object):
    """Pre-computes the descriptors of a query set and a gallery set for ONE configuration."""

    def __init__(self, q_feats, g_feats, num_rings=3, num_sectors=8, weight_function='linear',
                 normalization='raw', anchor_mode='nearest_vertex', rotation_mode='circular_shift',
                 rotation_search=True, rotation_upsample=8, min_valid_cell=0.5, position_sigma=0.35,
                 scale_search=False, heading_shift=None, multi_agg='conf_mean', **unused):
        if multi_agg not in MULTI_AGG_MODES:
            raise ValueError("multi_agg must be one of {}".format(MULTI_AGG_MODES))
        self.n_r, self.n_t = int(num_rings), int(num_sectors)
        self.anchor_mode = anchor_mode
        self.multi_agg = multi_agg
        self.rotation_mode = rotation_mode if rotation_search else 'none'
        self.upsample = int(rotation_upsample)
        self.position_sigma = float(position_sigma or 0.0)
        self.heading_shift = heading_shift          # optional [n_query] shifts in sectors (real IMU heading)
        qd, qv = q_feats.descriptor(self.n_r, self.n_t, weight_function, normalization, min_valid_cell)
        gd, gv = g_feats.descriptor(self.n_r, self.n_t, weight_function, normalization, min_valid_cell)
        q_scales = list(q_feats.meta.get('scales', [1.0]))
        g_scales = list(g_feats.meta.get('scales', [1.0]))
        qb = q_scales.index(1.0) if 1.0 in q_scales else 0
        self.qd, self.qv = qd[:, :, qb], qv[:, :, qb]                     # [nq, A, n_r, n_t]
        if scale_search:
            self.gd, self.gv, self.g_scales = gd, gv, np.asarray(g_scales, dtype=np.float64)
        else:
            gb = g_scales.index(1.0) if 1.0 in g_scales else 0
            self.gd, self.gv, self.g_scales = gd[:, :, gb:gb + 1], gv[:, :, gb:gb + 1], np.array([1.0])
        self.q_use, self.q_fallback = anchor_slot_mask(q_feats.anchor_used, anchor_mode)
        self.g_use, self.g_fallback = anchor_slot_mask(g_feats.anchor_used, anchor_mode)
        self.q_conf = np.asarray(q_feats.anchor_conf, dtype=np.float64)
        self.g_conf = np.asarray(g_feats.anchor_conf, dtype=np.float64)
        self.q_off = np.asarray(q_feats.anchor_offset, dtype=np.float64)
        self.g_off = np.asarray(g_feats.anchor_offset, dtype=np.float64)
        # only keep the anchor slots that are ever used (saves a lot of work for single-anchor modes)
        self.q_slots = np.flatnonzero(self.q_use.any(axis=0))
        self.g_slots = np.flatnonzero(self.g_use.any(axis=0))

    def similarity(self, qi, g_idx):
        """query row ``qi`` vs gallery rows ``g_idx`` [K] -> (s_L [K], shift_sectors [K], info dict)."""
        g_idx = np.asarray(g_idx, dtype=np.int64)
        K = len(g_idx)
        qs, gs = self.q_slots, self.g_slots
        q = self.qd[qi][qs][None, :, None, None]                 # [1, Aq, 1, 1, n_r, n_t]
        qv = self.qv[qi][qs][None, :, None, None]
        g = self.gd[g_idx][:, gs][:, None]                       # [K, 1, Ag, S, n_r, n_t]
        gv = self.gv[g_idx][:, gs][:, None]
        fixed = None if self.heading_shift is None else float(self.heading_shift[qi])

        if self.anchor_mode == 'consistent_multi':
            # Consistent Multi-Anchor Voting: all active anchors must agree at the SAME (scale s, shift t)
            score_all, t_vals = rotation_match_curve(
                q, g, mode=self.rotation_mode, q_valid=qv, g_valid=gv,
                upsample=self.upsample, fixed_shift=fixed)       # [K, Aq, Ag, S, T]
            if self.position_sigma > 0:
                alpha = t_vals[None, None, None, None, :] * (2.0 * math.pi / self.n_t)
                og = self.g_off[g_idx][:, gs][:, None, :, None, None, :]
                oq = self.q_off[qi][qs][None, :, None, None, None, :]
                ca, sa = np.cos(alpha), np.sin(alpha)
                sc_div = self.g_scales[None, None, None, :, None]
                rx = (ca * og[..., 0] - sa * og[..., 1]) / sc_div
                ry = (sa * og[..., 0] + ca * og[..., 1]) / sc_div
                d2 = (oq[..., 0] - rx) ** 2 + (oq[..., 1] - ry) ** 2
                score_all = score_all * np.exp(-d2 / (2.0 * self.position_sigma ** 2))

            q_ok = self.q_use[qi][qs]                            # [Aq] bool (at least 1 True)
            g_ok = self.g_use[g_idx][:, gs]                      # [K, Ag] bool (at least 1 True per row)
            q_act = np.flatnonzero(q_ok)
            score_q = np.where(g_ok[:, None, :, None, None], score_all[:, q_act], -2.0)  # [K, Mq, Ag, S, T]
            best_q = np.maximum(score_q.max(axis=2), 0.0)        # [K, Mq, S, T]
            Mq = len(q_act)

            if self.multi_agg == 'mean':
                vote = best_q.mean(axis=1)                       # [K, S, T]
            elif self.multi_agg == 'conf_mean':
                wq = np.maximum(self.q_conf[qi][qs][q_act], 1e-6)
                wq = wq / wq.sum()
                vote = (best_q * wq[None, :, None, None]).sum(axis=1)
            elif self.multi_agg == 'top2_mean':
                if Mq <= 2:
                    vote = best_q.mean(axis=1)
                else:
                    top2 = np.partition(best_q, Mq - 2, axis=1)[:, -2:]
                    vote = top2.mean(axis=1)
            elif self.multi_agg == 'sym_mean':
                vf = best_q.mean(axis=1)
                best_g = np.maximum(score_q.max(axis=1), 0.0)    # [K, Ag, S, T]
                g_cnt = np.maximum(g_ok.sum(axis=1), 1)[:, None, None]
                vb = (best_g * g_ok[:, :, None, None]).sum(axis=1) / g_cnt
                vote = 0.5 * (vf + vb)

            flat = vote.reshape(K, -1)
            best = flat.argmax(axis=1)
            s_l = flat[np.arange(K), best]
            sc_i, ti = np.unravel_index(best, vote.shape[1:])
            return s_l, t_vals[ti], dict(scale=self.g_scales[sc_i], multi_agg=self.multi_agg)
        score, shift = rotation_match(q, g, mode=self.rotation_mode, q_valid=qv, g_valid=gv,
                                      upsample=self.upsample, fixed_shift=fixed)       # [K, Aq, Ag, S]
        if self.position_sigma > 0 and self.anchor_mode == 'multi_anchor':
            alpha = shift * (2.0 * math.pi / self.n_t)
            og = self.g_off[g_idx][:, gs][:, None, :, None, :]                           # [K,1,Ag,1,2]
            oq = self.q_off[qi][qs][None, :, None, None, :]                              # [1,Aq,1,1,2]
            ca, sa = np.cos(alpha), np.sin(alpha)
            rx = (ca * og[..., 0] - sa * og[..., 1]) / self.g_scales[None, None, None, :]
            ry = (sa * og[..., 0] + ca * og[..., 1]) / self.g_scales[None, None, None, :]
            d2 = (oq[..., 0] - rx) ** 2 + (oq[..., 1] - ry) ** 2
            score = score * np.exp(-d2 / (2.0 * self.position_sigma ** 2))
        ok = self.q_use[qi][qs][None, :, None, None] & self.g_use[g_idx][:, gs][:, None, :, None]
        score = np.where(ok, score, -2.0)
        flat = score.reshape(K, -1)
        best = flat.argmax(axis=1)
        s_l = flat[np.arange(K), best]
        sh = shift.reshape(K, -1)[np.arange(K), best]
        aq, ag, sc = np.unravel_index(best, score.shape[1:])
        s_l = np.where(s_l < -1.5, 0.0, s_l)                    # no usable anchor pair -> neutral 0
        return s_l, sh, dict(q_anchor=qs[aq], g_anchor=gs[ag], scale=self.g_scales[sc])

    def similarity_matrix(self, q_rows, g_rows, chunk=None, progress=None):
        """Full [len(q_rows), len(g_rows)] matrix (full-gallery fusion).  CPU, chunked per query."""
        q_rows = np.asarray(q_rows, dtype=np.int64)
        g_rows = np.asarray(g_rows, dtype=np.int64)
        if (self.anchor_mode in ('image_center', 'nearest_vertex')
                and self.rotation_mode in ('none', 'circular_shift')
                and self.heading_shift is None):
            qa = self.q_use[q_rows].argmax(axis=1)
            ga = self.g_use[g_rows].argmax(axis=1)
            mq = self.qv[q_rows, qa].astype(np.float64)             # [Q, n_r, n_t]
            q = self.qd[q_rows, qa].astype(np.float64) * mq
            q2 = q * q
            D = self.n_r * self.n_t
            qf = q.reshape(len(q_rows), D)
            q2f = q2.reshape(len(q_rows), D)
            mqf = mq.reshape(len(q_rows), D)
            shifts = [0] if self.rotation_mode == 'none' else range(self.n_t)
            best = np.full((len(q_rows), len(g_rows)), -2.0, dtype=np.float64)
            for si in range(len(self.g_scales)):
                mg = self.gv[g_rows, ga, si].astype(np.float64)     # [G, n_r, n_t]
                g = self.gd[g_rows, ga, si].astype(np.float64) * mg
                g2 = g * g
                for t in shifts:
                    gr = np.roll(g, t, axis=-1).reshape(len(g_rows), D)
                    g2r = np.roll(g2, t, axis=-1).reshape(len(g_rows), D)
                    mgr = np.roll(mg, t, axis=-1).reshape(len(g_rows), D)
                    num = qf @ gr.T
                    den_q = q2f @ mgr.T
                    den_g = mqf @ g2r.T
                    ov = (mqf @ mgr.T) / float(D)
                    denom = np.sqrt(np.maximum(den_q * den_g, 0.0))
                    sc = np.where(denom > 1e-12, num / np.maximum(denom, 1e-12), 0.0)
                    sc = np.where(ov >= 0.5 - 1e-9, sc, -1.0)
                    best = np.maximum(best, np.clip(sc, -1.0, 1.0))
            ok = self.q_use[q_rows, qa][:, None] & self.g_use[g_rows, ga][None, :]
            best = np.where(ok & (best >= -1.5), best, 0.0)
            return best.astype(np.float32)

        out = np.zeros((len(q_rows), len(g_rows)), dtype=np.float32)
        step = chunk or 4096
        for n, qi in enumerate(q_rows):
            for c0 in range(0, len(g_rows), step):
                out[n, c0:c0 + step] = self.similarity(qi, g_rows[c0:c0 + step])[0]
            if progress and (n + 1) % 200 == 0:
                progress(n + 1)
        return out
