# -*- coding: utf-8 -*-
"""Loss terms + LossManager (every term can be switched on/off from the config).

    loss_manager = build_losses(config)            # losses/registry.py
    total_loss   = loss_manager(outputs, batch)    # outputs = (out_satellite, out_drone)
    loss_manager.last.raw / .weighted / .stats     # per-term raw value, weighted value, extra stats

Conventions inherited from the original train loop (kept, not changed):
* ``outputs[0]`` is the SATELLITE branch, ``outputs[1]`` the DRONE branch
  (train.py calls ``model(satellite, drone)``; the weights are shared).
* a head returns ``[logits, embedding]``; multi-branch heads return lists of the same length.
* multi-branch terms are averaged over the branches, exactly like ``losses/loss.py``.

A disabled term is never constructed and never evaluated.
"""
from __future__ import print_function

import math
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .TripletLoss import normalize as _legacy_normalize, euclidean_dist as _legacy_euclidean_dist
from .FocalLoss import FocalLoss


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _zero_like(t):
    """Exact zero that stays attached to the graph (no NaN, correct device/dtype)."""
    return (t.float() * 0.0).sum()


class LossBreakdown(object):
    def __init__(self):
        self.total = None
        self.raw = OrderedDict()
        self.weighted = OrderedDict()
        self.stats = OrderedDict()
        self.skipped = OrderedDict()

    def as_floats(self):
        f = lambda v: float(v.detach()) if torch.is_tensor(v) else float(v)  # noqa: E731
        return dict(total=f(self.total), raw={k: f(v) for k, v in self.raw.items()},
                    weighted={k: f(v) for k, v in self.weighted.items()})


class LossContext(object):
    """Everything a term may need for one batch."""

    def __init__(self, out_sat, out_drone, labels_sat, labels_drone, lonlat=None, batch=None):
        self.cls_sat, self.feat_sat = out_sat
        self.cls_drone, self.feat_drone = out_drone
        self.labels_sat = labels_sat
        self.labels_drone = labels_drone if labels_drone is not None else labels_sat
        self.lonlat = lonlat
        self.batch = batch or {}

    @property
    def any_tensor(self):
        t = self.feat_sat if self.feat_sat is not None else self.cls_sat
        return _as_list(t)[0]


# --------------------------------------------------------------------------------------
# mining that cannot produce NaN / shape errors
# --------------------------------------------------------------------------------------
def masked_mining(dist, labels, negative='hard', cross_domain_split=None):
    """Hardest positive / hardest (or mean) negative per anchor, with masks.

    Identical to TripletLoss.hard_example_mining / example_mining when every label has the
    same number of samples (the only case the original ``.view(N, -1)`` code supports), but it
    also works for ragged batches and returns ``valid`` = anchors that have >=1 positive and
    >=1 negative.  ``cross_domain_split`` = n/2 restricts candidates to the other domain
    (SameDomainTripletLoss of the original repo).
    """
    n = dist.size(0)
    lab = labels.view(-1)
    is_pos = lab.unsqueeze(0).eq(lab.unsqueeze(1))
    is_neg = ~is_pos
    if cross_domain_split is not None:
        dom = torch.arange(n, device=dist.device) >= int(cross_domain_split)
        cross = dom.unsqueeze(0) != dom.unsqueeze(1)
        is_pos = is_pos & cross
        is_neg = is_neg & cross
    has_pos = is_pos.any(dim=1)
    has_neg = is_neg.any(dim=1)
    valid = has_pos & has_neg
    neg_inf = torch.finfo(dist.dtype).min
    pos_inf = torch.finfo(dist.dtype).max
    dist_ap = dist.masked_fill(~is_pos, neg_inf).max(dim=1)[0]
    if negative == 'hard':
        dist_an = dist.masked_fill(~is_neg, pos_inf).min(dim=1)[0]
    elif negative == 'mean':
        cnt = is_neg.sum(dim=1).clamp_min(1).to(dist.dtype)
        dist_an = (dist * is_neg.to(dist.dtype)).sum(dim=1) / cnt
    else:
        raise ValueError("negative must be 'hard' or 'mean'")
    return dist_ap, dist_an, valid


# --------------------------------------------------------------------------------------
# terms
# --------------------------------------------------------------------------------------
class LossTerm(nn.Module):
    name = 'term'
    requires = ()          # subset of {'logits', 'embedding', 'gps'}

    def __init__(self, cfg):
        super(LossTerm, self).__init__()
        self.cfg = dict(cfg or {})
        self.weight = float(self.cfg.get('weight', 1.0))
        self.monitor_only = bool(self.cfg.get('monitor_only', False))

    def forward(self, ctx):  # -> (raw loss tensor, stats dict)
        raise NotImplementedError


class CrossEntropyTerm(LossTerm):
    """Representation learning.  type: CELoss (default) | FocalLoss(alpha, gamma)."""
    name = 'cross_entropy'
    requires = ('logits',)

    def __init__(self, cfg, nclasses=None):
        super(CrossEntropyTerm, self).__init__(cfg)
        kind = self.cfg.get('type', 'CELoss')
        if kind in ('CELoss', 'ce', 'cross_entropy'):
            self.fn = nn.CrossEntropyLoss(label_smoothing=float(self.cfg.get('label_smoothing', 0.0)))
        elif kind in ('FocalLoss', 'focal'):
            if nclasses is None:
                raise ValueError("FocalLoss needs nclasses")
            self.fn = FocalLoss(alpha=float(self.cfg.get('alpha', 0.25)), gamma=float(self.cfg.get('gamma', 2)),
                                num_classes=int(nclasses))
        else:
            raise ValueError("unknown cross_entropy.type '{}'".format(kind))

    def _one(self, logits, labels):
        ls = _as_list(logits)
        loss = 0
        for o in ls:
            loss = loss + self.fn(o.float(), labels)
        return loss / len(ls)

    def forward(self, ctx):
        return self._one(ctx.cls_sat, ctx.labels_sat) + self._one(ctx.cls_drone, ctx.labels_drone), {}


class _MetricTerm(LossTerm):
    """Common code of the triplet family: [satellite ; drone] are concatenated per branch."""
    requires = ('embedding',)
    negative = 'hard'
    cross_domain = False

    def _pair_loss(self, dist_ap, dist_an):
        raise NotImplementedError

    def _one(self, f_sat, f_drone, labels):
        x = torch.cat((f_sat, f_drone), dim=0).float()
        lab = torch.cat((labels, labels), dim=0)
        x = _legacy_normalize(x, axis=-1)
        dist = _legacy_euclidean_dist(x, x)
        split = x.size(0) // 2 if self.cross_domain else None
        ap, an, valid = masked_mining(dist, lab, negative=self.negative, cross_domain_split=split)
        n_valid = int(valid.sum())
        if n_valid == 0:
            return _zero_like(x), 0
        return self._pair_loss(ap[valid], an[valid]), n_valid

    def forward(self, ctx):
        fs, fd = _as_list(ctx.feat_sat), _as_list(ctx.feat_drone)
        if len(fs) != len(fd):
            raise ValueError("{}: satellite has {} branches, drone {}".format(self.name, len(fs), len(fd)))
        loss, n_valid = 0, []
        for a, b in zip(fs, fd):
            l, n = self._one(a, b, ctx.labels_sat)
            loss = loss + l
            n_valid.append(n)
        return loss / len(fs), {'valid_anchors': min(n_valid), 'no_pair_branches': sum(1 for n in n_valid if n == 0)}


class TripletTerm(_MetricTerm):
    """Eq. (5) of the paper, as implemented upstream (``TripletLoss``):
    hardest positive, MEAN of the negatives, Euclidean distance of L2-normalised features,
    margin 0.3.   mining: mean (upstream 'TripletLoss') | hard (upstream 'HardMiningTripletLoss').
    margin: null -> soft-margin  log(1 + exp(-(d_an - d_ap)))."""
    name = 'triplet'

    def __init__(self, cfg):
        super(TripletTerm, self).__init__(cfg)
        self.negative = {'mean': 'mean', 'hard': 'hard'}[self.cfg.get('mining', 'mean')]
        m = self.cfg.get('margin', 0.3)
        self.margin = None if m is None else float(m)
        self.hard_factor = float(self.cfg.get('hard_factor', 0.0))

    def _pair_loss(self, ap, an):
        ap = ap * (1.0 + self.hard_factor)
        an = an * (1.0 - self.hard_factor)
        if self.margin is None:
            return F.softplus(-(an - ap)).mean()
        return F.relu(ap - an + self.margin).mean()


class HardTripletTerm(TripletTerm):
    name = 'hard_triplet'

    def __init__(self, cfg):
        cfg = dict(cfg or {})
        cfg.setdefault('mining', 'hard')
        super(HardTripletTerm, self).__init__(cfg)


class SameDomainTripletTerm(_MetricTerm):
    """Upstream ``SameDomainTripletLoss``: positives/negatives are mined in the OTHER view only."""
    name = 'same_domain_triplet'
    cross_domain = True

    def __init__(self, cfg):
        super(SameDomainTripletTerm, self).__init__(cfg)
        self.margin = float(self.cfg.get('margin', 0.3))

    def _pair_loss(self, ap, an):
        return F.relu(ap - an + self.margin).mean()


class WeightedSoftTripletTerm(_MetricTerm):
    """Soft-weighted triplet loss, AS IMPLEMENTED (``WeightedSoftTripletLoss``):

        L = mean_a log(1 + exp(alpha * (d(a, p*) - d(a, n*))))        alpha = 3

    d = Euclidean distance between L2-normalised embeddings, p* = hardest positive,
    n* = hardest negative inside the concatenated [satellite ; drone] batch.
    Paper Eq. (6) prints ``D(a,p) - D(a,p)`` (a typo) and calls D a cosine similarity; the code
    is the reference here.  softplus() is the numerically stable form of the same expression.
    """
    name = 'weighted_triplet'

    def __init__(self, cfg):
        super(WeightedSoftTripletTerm, self).__init__(cfg)
        self.alpha = float(self.cfg.get('alpha', 3.0))

    def _pair_loss(self, ap, an):
        return F.softplus(self.alpha * (ap - an)).mean()


class ContrastiveTerm(LossTerm):
    """Upstream option feature_loss=ContrastiveLoss (pytorch-metric-learning)."""
    name = 'contrastive'
    requires = ('embedding',)

    def __init__(self, cfg):
        super(ContrastiveTerm, self).__init__(cfg)
        try:
            from pytorch_metric_learning import losses as pml
        except ImportError:
            raise ImportError("contrastive loss needs: pip install pytorch-metric-learning")
        self.fn = pml.ContrastiveLoss(pos_margin=float(self.cfg.get('pos_margin', 0)),
                                      neg_margin=float(self.cfg.get('neg_margin', 1)))

    def forward(self, ctx):
        fs, fd = _as_list(ctx.feat_sat), _as_list(ctx.feat_drone)
        loss = 0
        for a, b in zip(fs, fd):
            loss = loss + self.fn(torch.cat((a, b), 0).float(), torch.cat((ctx.labels_sat, ctx.labels_sat), 0))
        return loss / len(fs), {}


class MutualKLTerm(LossTerm):
    """Mutual learning on the class distributions.

    mode: legacy_implementation (default)
        what losses/loss.py computes:  KLDivLoss(batchmean)(log_softmax(O_s), softmax(O_d))
        = KL(P_drone || P_satellite), ONE direction, gradient flows through both branches
        (``Variable(x)`` does not detach).
    mode: paper_symmetric
        Eq. (7):  KL(P_d || P_s) + KL(P_s || P_d).
    temperature T (default 1): logits / T; scale_by_t2 multiplies by T^2 (Hinton et al.).
    detach_target: stop the gradient through the target distribution (default false = legacy).
    """
    name = 'mutual_kl'
    requires = ('logits',)

    def __init__(self, cfg):
        super(MutualKLTerm, self).__init__(cfg)
        self.mode = self.cfg.get('mode', 'legacy_implementation')
        if self.mode not in ('legacy_implementation', 'paper_symmetric'):
            raise ValueError("mutual_kl.mode must be legacy_implementation or paper_symmetric")
        self.T = float(self.cfg.get('temperature', 1.0))
        if self.T <= 0:
            raise ValueError("mutual_kl.temperature must be > 0")
        self.scale_by_t2 = bool(self.cfg.get('scale_by_t2', False))
        self.detach_target = bool(self.cfg.get('detach_target', False))
        self.kl = nn.KLDivLoss(reduction='batchmean')

    def _kl(self, student_logits, teacher_logits):
        t = teacher_logits.float() / self.T
        if self.detach_target:
            t = t.detach()
        return self.kl(F.log_softmax(student_logits.float() / self.T, dim=1), F.softmax(t, dim=1))

    def forward(self, ctx):
        cs, cd = _as_list(ctx.cls_sat), _as_list(ctx.cls_drone)
        if len(cs) != len(cd):
            raise ValueError("mutual_kl: satellite has {} branches, drone {}".format(len(cs), len(cd)))
        loss = 0
        for s, d in zip(cs, cd):
            l = self._kl(s, d)                    # KL(P_d || P_s)  (legacy direction)
            if self.mode == 'paper_symmetric':
                l = l + self._kl(d, s)            # + KL(P_s || P_d)
            loss = loss + l
        loss = loss / len(cs)
        if self.scale_by_t2:
            loss = loss * (self.T ** 2)
        return loss, {}


class ContinuousTerm(LossTerm):
    """``ContinuousLoss`` (distance-aware regulariser on SATELLITE embeddings).

    Uses losses/ContinuousLoss.py (MSE(||f_i-f_j||, min(alpha*d, 2)),
    equirectangular metres, default radius 60 m, alpha 0.01).
    Needs lon/lat of every sample: batch['lonlat'] ([B,2] = lon, lat in degrees) or the TRAIN geo_meta.
    """
    name = 'continuous'
    requires = ('embedding', 'gps')

    def __init__(self, cfg, geo_meta=None):
        super(ContinuousTerm, self).__init__(cfg)
        self.variant = self.cfg.get('variant', 'main')
        if self.variant != 'main':
            raise ValueError("continuous.variant must be 'main', got {!r}".format(self.variant))
        alpha = float(self.cfg.get('alpha', 0.01))
        from .ContinuousLoss import ContinuousLoss
        self.fn = ContinuousLoss(alpha=alpha, radius_m=float(self.cfg.get('radius', 60.0)))
        self.register_buffer('class_lonlat', None, persistent=False)
        if geo_meta is not None:
            ll = torch.as_tensor(geo_meta.latlon, dtype=torch.float64)      # [C, 2] = lat, lon
            self.class_lonlat = torch.stack((ll[:, 1], ll[:, 0]), dim=1)    # -> lon, lat

    def forward(self, ctx):
        lonlat = ctx.lonlat
        if lonlat is None:
            if self.class_lonlat is None:
                raise ValueError("continuous loss needs batch['lonlat'] or the TRAIN GPS metadata")
            lonlat = self.class_lonlat.to(ctx.labels_sat.device)[ctx.labels_sat]
        if not bool(torch.isfinite(lonlat).all()):
            keep = torch.isfinite(lonlat).all(dim=1)
            if int(keep.sum()) < 2:
                return _zero_like(ctx.any_tensor), {'n_pairs': 0}
            feats = ctx.feat_sat
            feats = [f[keep] for f in feats] if isinstance(feats, (list, tuple)) else feats[keep]
            return self.fn(feats, lonlat[keep]), {}
        feats = ctx.feat_sat
        if isinstance(feats, tuple):
            feats = list(feats)
        loss = self.fn(feats, lonlat)
        stats = {}
        if hasattr(self.fn, 'last_pair_count'):
            stats['n_pairs'] = self.fn.last_pair_count
        return loss, stats


# --------------------------------------------------------------------------------------
# manager
# --------------------------------------------------------------------------------------
class LossManager(nn.Module):
    def __init__(self, terms, provides=None, on_incompatible='error', head_name=None):
        super(LossManager, self).__init__()
        self.terms = nn.ModuleDict(terms)
        self.head_name = head_name
        self.last = LossBreakdown()
        self.n_nonfinite = 0
        if provides is not None:
            self.check_compat(provides, on_incompatible)

    # -- compatibility with the head ------------------------------------------------
    def check_compat(self, provides, on_incompatible='error'):
        provides = set(provides)
        bad = [(n, r) for n, t in self.terms.items() for r in t.requires
               if r in ('logits', 'embedding') and r not in provides]
        if not bad:
            return
        msg = "; ".join("loss '{}' needs '{}'".format(n, r) for n, r in bad)
        msg = "head '{}' provides {} but {}".format(self.head_name, sorted(provides), msg)
        if on_incompatible == 'error':
            raise ValueError(msg + ". Disable these losses or choose another head.")
        for n, _ in bad:
            if n in self.terms:
                del self.terms[n]
                self.last.skipped[n] = 'incompatible with head'
        print("[LossManager] WARNING: " + msg + " -> removed")

    @property
    def enabled(self):
        return list(self.terms.keys())

    @property
    def lambda_cont(self):
        """Weight of the geographic continuous term."""
        if 'continuous' in self.terms and not self.terms['continuous'].monitor_only:
            return float(self.terms['continuous'].weight)
        return 0.0

    # -- forward ------------------------------------------------------------------------
    def forward(self, outputs, batch=None, labels=None, labels2=None, return_dict=False):
        """New API   : loss_manager((out_sat, out_drone), {'labels': ..., 'labels_drone': ..., 'lonlat': ...})
           Legacy API: loss_manager(out_sat, out_drone, labels, labels2, return_dict=True)  (train.py loop)"""
        legacy = not isinstance(batch, dict) and batch is not None and labels is not None
        if legacy:
            out_sat, out_drone = outputs, batch
            ctx = LossContext(out_sat, out_drone, labels, labels2)
        else:
            if isinstance(outputs, dict):
                out_sat, out_drone = outputs['satellite'], outputs['drone']
            else:
                out_sat, out_drone = outputs
            batch = batch or {}
            if 'labels' not in batch:
                raise ValueError("batch must contain 'labels'")
            ctx = LossContext(out_sat, out_drone, batch['labels'], batch.get('labels_drone'),
                              lonlat=batch.get('lonlat'), batch=batch)

        bd = LossBreakdown()
        total = 0
        for name, term in self.terms.items():
            if term.monitor_only:
                with torch.no_grad():
                    raw, stats = term(ctx)
                w = raw * 0.0
            else:
                raw, stats = term(ctx)
                w = raw * term.weight
                total = total + w
            bd.raw[name] = raw
            bd.weighted[name] = w
            if stats:
                bd.stats[name] = stats
        if not torch.is_tensor(total):
            total = _zero_like(ctx.any_tensor)
        if not bool(torch.isfinite(total.detach())):
            self.n_nonfinite += 1
        bd.total = total
        self.last = bd

        if legacy or return_dict:
            return self._legacy_dict(bd, ctx)
        return total

    def _legacy_dict(self, bd, ctx):
        zero = torch.tensor(0)
        metric_names = [n for n in ('weighted_triplet', 'triplet', 'hard_triplet', 'same_domain_triplet',
                                    'contrastive') if n in bd.weighted]
        tri = sum(bd.weighted[n] for n in metric_names) if metric_names else zero
        cont_name = 'continuous' if 'continuous' in bd.raw else None
        geo_stats = None
        if cont_name is not None:
            geo_stats = (bd.stats.get(cont_name) or {}).get('geo_stats')
            if geo_stats is None:
                geo_stats = dict(n_pairs=(bd.stats.get(cont_name) or {}).get('n_pairs', 0),
                                 pair_geo_dist_mean=None, pair_emb_dist_mean=None, pair_active_frac=None,
                                 emb_dist_all_mean=None, loss=float(bd.raw[cont_name].detach()))
        loss_original = bd.total
        if cont_name is not None and not self.terms[cont_name].monitor_only:
            loss_original = bd.total - bd.weighted[cont_name]
        return dict(loss=bd.total, loss_original=loss_original,
                    cls_loss=bd.weighted.get('cross_entropy', zero), triplet_loss=tri,
                    kl_loss=bd.weighted.get('mutual_kl', zero),
                    cont_loss=bd.raw.get(cont_name) if cont_name else None,
                    cont_in_loss=bool(cont_name and not self.terms[cont_name].monitor_only),
                    geo_stats=geo_stats, raw=bd.raw, weighted=bd.weighted, stats=bd.stats)

    def describe(self):
        rows = []
        for n, t in self.terms.items():
            extra = {k: v for k, v in t.cfg.items() if k not in ('enabled', 'weight')}
            rows.append("{}(weight={}{}{})".format(n, t.weight, ', monitor_only' if t.monitor_only else '',
                                                 ', ' + ', '.join('{}={}'.format(k, v) for k, v in extra.items())
                                                 if extra else ''))
        return ' + '.join(rows) if rows else '(no loss enabled)'
