# -*- coding: utf-8 -*-
"""Loss Registry.

    loss_manager = build_losses(config)
    total_loss   = loss_manager(outputs, batch)

``config`` may be the whole unified config (dict with a ``loss`` section), the ``loss``
section itself, or a legacy ``opt`` Namespace (cls_loss / feature_loss / kl_loss / cont_weight).

loss:
  cross_entropy:          {enabled: true,  weight: 1.0, type: CELoss}
  weighted_triplet:       {enabled: true,  weight: 1.0, alpha: 3.0}
  triplet:                {enabled: false, weight: 1.0, margin: 0.3, mining: mean}
  hard_triplet:           {enabled: false, weight: 1.0, margin: 0.3}
  same_domain_triplet:    {enabled: false, weight: 1.0, margin: 0.3}
  contrastive:            {enabled: false, weight: 1.0}
  mutual_kl:              {enabled: true,  weight: 1.0, mode: legacy_implementation, temperature: 1.0}
  continuous:             {enabled: false, weight: 0.1,  variant: main, alpha: 0.01, radius: 60.0}
"""
from __future__ import print_function

import argparse
from collections import OrderedDict

from .loss_manager import (LossManager, CrossEntropyTerm, TripletTerm, HardTripletTerm,
                           SameDomainTripletTerm, WeightedSoftTripletTerm, ContrastiveTerm,
                           MutualKLTerm, ContinuousTerm)

# name -> (builder(cfg, ctx) -> term)
LOSS_REGISTRY = OrderedDict()


def register_loss(name, builder, aliases=()):
    LOSS_REGISTRY[name] = builder
    for a in aliases:
        _ALIASES[a] = name


_ALIASES = {}

register_loss('cross_entropy', lambda c, x: CrossEntropyTerm(c, nclasses=x.get('nclasses')),
              aliases=('ce', 'CELoss', 'cls'))
register_loss('weighted_triplet', lambda c, x: WeightedSoftTripletTerm(c),
              aliases=('weighted_soft_triplet', 'WeightedSoftTripletLoss', 'soft_weighted_triplet'))
register_loss('triplet', lambda c, x: TripletTerm(c), aliases=('TripletLoss',))
register_loss('hard_triplet', lambda c, x: HardTripletTerm(c), aliases=('HardMiningTripletLoss',))
register_loss('same_domain_triplet', lambda c, x: SameDomainTripletTerm(c), aliases=('SameDomainTripletLoss',))
register_loss('contrastive', lambda c, x: ContrastiveTerm(c), aliases=('ContrastiveLoss',))
register_loss('mutual_kl', lambda c, x: MutualKLTerm(c), aliases=('kl', 'KLLoss', 'mutual_learning'))
register_loss('continuous', lambda c, x: ContinuousTerm(c, geo_meta=x.get('geo_meta')),
              aliases=('ContinuousLoss',))

# canonical evaluation order = order of the original Loss.forward (cls -> feature -> kl -> geo)
ORDER = ['cross_entropy', 'weighted_triplet', 'triplet', 'hard_triplet', 'same_domain_triplet',
         'contrastive', 'mutual_kl', 'continuous']


def loss_names():
    return list(LOSS_REGISTRY.keys())


def legacy_opt_to_loss_cfg(opt):
    """cls_loss / feature_loss / kl_loss / cont_weight of the original CLI -> unified loss section.

    Reproduces losses/loss.py exactly: every weight is 1, the KL is the one-direction legacy form,
    margin 0.3 / alpha 3 are the constants hard-coded upstream.
    """
    g = lambda k, d=None: getattr(opt, k, d)  # noqa: E731
    cfg = OrderedDict()
    if g('cls_loss') == 'CELoss':
        cfg['cross_entropy'] = dict(enabled=True, weight=1.0, type='CELoss')
    elif g('cls_loss') == 'FocalLoss':
        cfg['cross_entropy'] = dict(enabled=True, weight=1.0, type='FocalLoss', alpha=0.25, gamma=2)
    fl = g('feature_loss')
    if fl == 'TripletLoss':
        cfg['triplet'] = dict(enabled=True, weight=1.0, margin=0.3, mining='mean')
    elif fl == 'HardMiningTripletLoss':
        cfg['hard_triplet'] = dict(enabled=True, weight=1.0, margin=0.3)
    elif fl == 'SameDomainTripletLoss':
        cfg['same_domain_triplet'] = dict(enabled=True, weight=1.0, margin=0.3)
    elif fl == 'WeightedSoftTripletLoss':
        cfg['weighted_triplet'] = dict(enabled=True, weight=1.0, alpha=3.0)
    elif fl == 'ContrastiveLoss':
        cfg['contrastive'] = dict(enabled=True, weight=1.0, pos_margin=0, neg_margin=1)
    if g('kl_loss') == 'KLLoss':
        cfg['mutual_kl'] = dict(enabled=True, weight=1.0, mode='legacy_implementation')
    cw = float(g('cont_weight', 0.0) or 0.0)
    if cw > 0:
        cfg['continuous'] = dict(enabled=True, weight=cw, variant='main', alpha=float(g('cont_alpha', 0.01)),
                                 radius=float(g('cont_radius_m', 60.0)))
    return cfg


def _extract(config):
    """-> (loss section dict, context dict)."""
    ctx = {}
    if isinstance(config, argparse.Namespace) or (hasattr(config, '__dict__') and not isinstance(config, dict)):
        opt = config
        ctx['nclasses'] = getattr(opt, 'nclasses', None)
        ctx['head'] = getattr(opt, 'head', None)
        ctx['hybrid_base_head'] = getattr(opt, 'hybrid_base_head', None)
        ctx['on_incompatible'] = getattr(opt, 'loss_on_incompatible', 'error')
        section = getattr(opt, 'loss_cfg', None)
        if section is None:
            section = legacy_opt_to_loss_cfg(opt)
        return dict(section), ctx
    if not isinstance(config, dict):
        raise TypeError("build_losses expects a dict config or a Namespace")
    if 'loss' in config and isinstance(config['loss'], dict):
        model = config.get('model', {}) or {}
        ctx['nclasses'] = model.get('nclasses')
        ctx['head'] = model.get('head')
        ctx['hybrid_base_head'] = model.get('hybrid_base_head')
        section = dict(config['loss'])
        ctx['on_incompatible'] = section.pop('on_incompatible', 'error')
        return section, ctx
    section = dict(config)
    ctx['on_incompatible'] = section.pop('on_incompatible', 'error')
    return section, ctx


def build_losses(config, geo_meta=None, nclasses=None, head=None, verbose=False):
    """Build a LossManager with ONLY the enabled terms."""
    section, ctx = _extract(config)
    ctx['geo_meta'] = geo_meta
    if nclasses is not None:
        ctx['nclasses'] = nclasses
    if head is not None:
        ctx['head'] = head

    normalised = OrderedDict()
    for key, cfg in section.items():
        name = _ALIASES.get(key, key)
        if name not in LOSS_REGISTRY:
            raise KeyError("unknown loss '{}'. Known: {}".format(key, ', '.join(LOSS_REGISTRY)))
        if cfg is None:
            cfg = {}
        if isinstance(cfg, bool):
            cfg = {'enabled': cfg}
        if not isinstance(cfg, dict):
            raise TypeError("loss.{} must be a mapping".format(key))
        if name in normalised:
            raise KeyError("loss '{}' given twice".format(name))
        normalised[name] = dict(cfg)

    terms = OrderedDict()
    for name in ORDER:
        cfg = normalised.get(name)
        if cfg is None or not cfg.get('enabled', False):
            continue                                   # disabled -> never built, never evaluated
        w = float(cfg.get('weight', 1.0))
        if w < 0:
            raise ValueError("loss.{}.weight must be >= 0".format(name))
        if w == 0 and not cfg.get('monitor_only', False):
            continue                                   # weight 0 == off (use monitor_only to log it)
        terms[name] = LOSS_REGISTRY[name](cfg, ctx)

    provides, head_name = None, ctx.get('head')
    if head_name:
        from models.Head.registry import resolve_head, is_hybrid_name
        base = ctx.get('hybrid_base_head') if is_hybrid_name(head_name) else head_name
        if base:
            provides = resolve_head(base)[0].provides
    mgr = LossManager(terms, provides=provides, on_incompatible=ctx.get('on_incompatible', 'error'),
                      head_name=head_name)
    if verbose:
        print("[LossManager] " + mgr.describe())
    return mgr


def build_training_loss(opt, geo_meta=None):
    """Used by train.py.

    * opt.loss_cfg is None  -> the ORIGINAL ``losses.loss.Loss`` (bit-identical legacy path).
    * opt.loss_cfg is a dict -> LossManager (unified config).
    """
    if getattr(opt, 'loss_cfg', None) is None:
        from .loss import Loss
        return Loss(opt, geo_meta=geo_meta)
    needs_geo = bool((opt.loss_cfg.get('continuous') or {}).get('enabled'))
    mgr = build_losses(opt, geo_meta=geo_meta if needs_geo else None, verbose=True)
    return mgr
