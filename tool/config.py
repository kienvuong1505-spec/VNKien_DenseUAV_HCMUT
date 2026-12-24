# -*- coding: utf-8 -*-
"""Unified YAML configuration (no torch import here).

    cfg = load_config('configs/vit_radial_hcmut.yaml', overrides=['model.head=radial', 'loss.mutual_kl.enabled=false'])
    opt = config_to_opt(cfg)        # flat Namespace understood by the original train.py / test.py code

* ``_base_: other.yaml`` (relative to the file) is merged first (deep merge).
* overrides are ``dotted.key=value``; the value is parsed as YAML (true, 0.1, [1, 2], null ...).
* a legacy flat ``opts.yaml`` (backbone/head/... at top level) is accepted as is.
"""
from __future__ import print_function

import argparse
import copy
import os

import yaml

# defaults of the original train.py parser (kept identical)
LEGACY_DEFAULTS = dict(
    gpu_ids='0', name='test', data_dir='', num_worker=4, batchsize=16, pad=0, h=224, w=224,
    rr='uav', ra='satellite', re='satellite', cj='no', erasing_p=0.3, warm_epoch=0, lr=0.003,
    DA=False, droprate=0.5, autocast=True, block=2, cls_loss='CELoss',
    feature_loss='WeightedSoftTripletLoss', kl_loss='KLLoss', sample_num=1, num_epochs=120,
    num_bottleneck=512, load_from='', backbone='ViTB-224', head='FSRA', head_pool='max',
    exp='', output_dir='', seed=666, no_autocast=False, accum_steps=1, lr_milestones='orig',
    resume='', force_resume=False, save_every=1, save_best=1, freeze_backbone_epochs=0,
    smoke_test=False, smoke_iters=3, max_iters_per_epoch=0, debug_stop_after_epoch=-1,
    backbone_pretrained=1, backbone_weights='', cont_weight=0.0, cont_alpha=0.01,
    cont_radius_m=60.0, geo_radius=60.0, geo_min_dist=1.0, gps_file='', gps_order='auto',
    sampler='auto', geo_batch_ratio=1.0, geo_group_size=2, geo_partner='uniform')

# unified section.key -> legacy flat key
MODEL_MAP = dict(backbone='backbone', head='head', head_pool='head_pool', embedding_dim='num_bottleneck',
                 num_bottleneck='num_bottleneck', block='block', droprate='droprate', h='h', w='w',
                 nclasses='nclasses', load_from='load_from', pretrained='backbone_pretrained',
                 backbone_pretrained='backbone_pretrained', backbone_weights='backbone_weights',
                 hybrid_base_head='hybrid_base_head')
DATA_MAP = dict(data_dir='data_dir', test_dir='test_dir', batchsize='batchsize', batch_size='batchsize',
                num_worker='num_worker', workers='num_worker', pad='pad', rr='rr', ra='ra', re='re', cj='cj',
                erasing_p='erasing_p', DA='DA', sample_num='sample_num', sampler='sampler',
                gps_file='gps_file', gps_order='gps_order', geo_batch_ratio='geo_batch_ratio',
                geo_group_size='geo_group_size', geo_partner='geo_partner', geo_radius='geo_radius',
                geo_min_dist='geo_min_dist')
TRAIN_MAP = dict(name='name', exp='exp', output_dir='output_dir', lr='lr', num_epochs='num_epochs',
                 epochs='num_epochs', warm_epoch='warm_epoch', autocast='autocast', amp='autocast',
                 accum_steps='accum_steps', lr_milestones='lr_milestones', seed='seed', resume='resume',
                 freeze_backbone_epochs='freeze_backbone_epochs', save_every='save_every',
                 save_best='save_best', gpu_ids='gpu_ids', smoke_test='smoke_test', smoke_iters='smoke_iters',
                 max_iters_per_epoch='max_iters_per_epoch', force_resume='force_resume')
SECTION_MAPS = dict(model=MODEL_MAP, data=DATA_MAP, train=TRAIN_MAP)
PASSTHROUGH_SECTIONS = ('geometry', 'hybrid', 'segmentation', 'quality', 'eval')


def deep_merge(base, extra):
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def load_yaml_with_base(path):
    cfg = _load_yaml(path)
    base = cfg.pop('_base_', None)
    if base:
        bases = base if isinstance(base, (list, tuple)) else [base]
        merged = {}
        for b in bases:
            bp = b if os.path.isabs(b) else os.path.join(os.path.dirname(os.path.abspath(path)), b)
            merged = deep_merge(merged, load_yaml_with_base(bp))
        cfg = deep_merge(merged, cfg)
    return cfg


def apply_overrides(cfg, overrides):
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if '=' not in item:
            raise ValueError("override must be key=value, got '{}'".format(item))
        key, raw = item.split('=', 1)
        value = yaml.safe_load(raw) if raw != '' else ''
        node = cfg
        parts = key.strip().split('.')
        for p in parts[:-1]:
            if not isinstance(node.get(p), dict):
                node[p] = {}
            node = node[p]
        node[parts[-1]] = value
    return cfg


def load_config(path=None, overrides=None):
    cfg = load_yaml_with_base(path) if path else {}
    return apply_overrides(cfg, overrides)


def is_legacy_flat(cfg):
    return 'model' not in cfg and ('backbone' in cfg or 'head' in cfg)


def _canonical_backbone(name):
    try:
        from models.Head.registry import canonical_backbone
        return canonical_backbone(name)
    except Exception:
        return name


def config_to_opt(cfg, require_data=True, defaults=True):
    """Unified config (or legacy flat opts.yaml) -> flat Namespace for the original code."""
    d = dict(LEGACY_DEFAULTS) if defaults else {}
    if is_legacy_flat(cfg):
        d.update(cfg)
        d.setdefault('loss_cfg', None)
        return argparse.Namespace(**d)
    for section, mapping in SECTION_MAPS.items():
        for k, v in (cfg.get(section) or {}).items():
            if k in mapping:
                d[mapping[k]] = v
            elif section == 'model' and k in ('name',):
                continue
            else:
                d[k] = v     # unknown keys are kept verbatim (e.g. new head options)
    if 'backbone' in d:
        d['backbone'] = _canonical_backbone(d['backbone'])
    if isinstance(d.get('backbone_pretrained'), bool):
        d['backbone_pretrained'] = int(d['backbone_pretrained'])
    loss = cfg.get('loss')
    d['loss_cfg'] = copy.deepcopy(loss) if isinstance(loss, dict) else None
    if isinstance(loss, dict):
        d['loss_on_incompatible'] = loss.get('on_incompatible', 'error')
        d['loss_cfg'].pop('on_incompatible', None)
        # mirror into the legacy fields (opts.yaml stays readable by old tools); the LossManager
        # is driven by loss_cfg only.
        en = lambda n: bool((loss.get(n) or {}).get('enabled'))  # noqa: E731
        d['cls_loss'] = ((loss.get('cross_entropy') or {}).get('type', 'CELoss')) if en('cross_entropy') else 'no'
        d['feature_loss'] = ('WeightedSoftTripletLoss' if en('weighted_triplet') else
                             'TripletLoss' if en('triplet') else
                             'HardMiningTripletLoss' if en('hard_triplet') else
                             'SameDomainTripletLoss' if en('same_domain_triplet') else
                             'ContrastiveLoss' if en('contrastive') else 'no')
        d['kl_loss'] = 'KLLoss' if en('mutual_kl') else 'no'
        cont = loss.get('continuous') or {}
        d['cont_weight'] = float(cont.get('weight', 0.0)) if en('continuous') else 0.0
        if en('continuous'):
            d['cont_alpha'] = float(cont.get('alpha', d.get('cont_alpha', 0.01)))
            d['cont_radius_m'] = float(cont.get('radius', d.get('cont_radius_m', 60.0)))
    for s in PASSTHROUGH_SECTIONS:
        if s in cfg:
            d[s] = copy.deepcopy(cfg[s])
    if require_data and not d.get('data_dir'):
        raise ValueError("data.data_dir is required")
    return argparse.Namespace(**d)


def dump_config(cfg, path):
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def add_config_args(parser):
    parser.add_argument('--config', default='', type=str, help='unified YAML config')
    parser.add_argument('--set', dest='overrides', action='append', default=[], metavar='KEY=VALUE',
                        help="override, e.g. --set model.head=radial --set loss.mutual_kl.enabled=false")
    return parser
