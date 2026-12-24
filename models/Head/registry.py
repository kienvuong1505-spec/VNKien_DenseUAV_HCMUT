# -*- coding: utf-8 -*-
"""Unified Head Registry.

    head = build_head(config)          # config: argparse.Namespace (legacy ``opt``) or a dict/YAML config

Design rules:
* ONE head is built per run -- the one selected by ``opt.head`` / ``model.head``.
  Nothing is concatenated automatically.
* Every pre-existing head class is imported from its ORIGINAL file and instantiated with
  the ORIGINAL signature ``Cls(opt)``.  The registry never changes a formula and never
  renames a parameter, so the ``state_dict`` keys of old checkpoints
  (``head.head.<...>``) are untouched.
* Aliases (``radial``, ``spatial``, ``cls``, ``avg`` ...) only map a friendly name to a
  canonical class plus, where the original code needs it, an ``opt`` override such as
  ``head_pool``.
* The metadata (input kind, output kind, what the head provides) is what the Loss
  Registry uses to refuse incompatible loss/head combinations.
"""
from __future__ import print_function

import argparse
import copy
import importlib
from collections import OrderedDict

# --------------------------------------------------------------------------------------
# metadata
# --------------------------------------------------------------------------------------
INPUT_VIT_TOKENS = 'vit_tokens'        # [B, 1+N, C]  (CLS first, then patch tokens)
INPUT_SWIN_TOKENS = 'swin_tokens'      # [B, N, C]    (no CLS token)
INPUT_CNN_MAP = 'cnn_map'              # [B, C, H, W]
INPUT_BUILDING_MASK = 'building_mask'  # geometry branch, not fed by the backbone

OUTPUT_SINGLE = 'single'               # [logits [B,K], embedding [B,D]]
OUTPUT_MULTI = 'multi_branch'          # train: [list logits, list emb]; eval: [list logits, emb [B,D,P]]
OUTPUT_DESCRIPTOR = 'descriptor'       # geometry descriptor only (no logits)


class HeadSpec(object):
    def __init__(self, name, target, group, input_kind, output_kind, aliases=(), notes='',
                 provides=('logits', 'embedding'), status='ok', origin=''):
        self.name = name
        self.target = target              # "relative.module:ClassName"
        self.group = group                # denseuav | custom | new
        self.input_kind = input_kind
        self.output_kind = output_kind
        self.aliases = tuple(aliases)
        self.notes = notes
        self.provides = tuple(provides)
        self.status = status              # ok | broken_upstream
        self.origin = origin              # which source tree the file comes from

    def load_class(self):
        mod_name, cls_name = self.target.split(':')
        mod = importlib.import_module(mod_name, package=__package__)
        return getattr(mod, cls_name)

    def as_dict(self):
        return dict(name=self.name, target=self.target, group=self.group, input=self.input_kind,
                    output=self.output_kind, aliases=list(self.aliases), provides=list(self.provides),
                    status=self.status, origin=self.origin, notes=self.notes)


_HEADS = OrderedDict()      # canonical name -> HeadSpec
_ALIASES = {}               # lower-case alias -> (canonical name, opt overrides dict)


def register_head(spec, alias_overrides=None):
    if spec.name in _HEADS:
        raise KeyError("head '{}' is already registered".format(spec.name))
    _HEADS[spec.name] = spec
    _ALIASES[spec.name.lower()] = (spec.name, {})
    for a in spec.aliases:
        _register_alias(a, spec.name, {})
    for a, ov in (alias_overrides or {}).items():
        _register_alias(a, spec.name, ov)
    return spec


def _register_alias(alias, canonical, overrides):
    key = alias.lower()
    if key in _ALIASES and _ALIASES[key][0] != canonical:
        raise KeyError("alias '{}' already points to '{}'".format(alias, _ALIASES[key][0]))
    _ALIASES[key] = (canonical, dict(overrides))


# ------------------------------------------------------------------ DenseUAV original heads
register_head(HeadSpec(
    'SingleBranch', '.SingleBranch:SingleBranch', 'denseuav', INPUT_VIT_TOKENS, OUTPUT_SINGLE,
    origin='DenseUAV',
    notes='CLS / Avg / Max / AvgMax pooling selected by opt.head_pool (global|avg|max|avg+max). '
          'AvgMax = avg + max (sum), as in the paper.'),
    alias_overrides={
        'cls': {'head_pool': 'global'}, 'global': {'head_pool': 'global'},
        'avg': {'head_pool': 'avg'}, 'avgpool': {'head_pool': 'avg'},
        'max': {'head_pool': 'max'}, 'maxpool': {'head_pool': 'max'},
        'avgmax': {'head_pool': 'avg+max'}, 'avg+max': {'head_pool': 'avg+max'},
        'avgmaxpool': {'head_pool': 'avg+max'},
    })
register_head(HeadSpec(
    'SingleBranchCNN', '.SingleBranch:SingleBranchCNN', 'denseuav', INPUT_CNN_MAP, OUTPUT_SINGLE,
    origin='DenseUAV', notes='Global average pooling for CNN feature maps.'))
register_head(HeadSpec(
    'SingleBranchSwin', '.SingleBranch:SingleBranchSwin', 'denseuav', INPUT_SWIN_TOKENS, OUTPUT_SINGLE,
    origin='DenseUAV', notes='Average pooling over Swin tokens (no CLS token).'))
register_head(HeadSpec(
    'GeM', '.GeM:GeM', 'denseuav', INPUT_VIT_TOKENS, OUTPUT_SINGLE, aliases=('gem', 'gempool'),
    origin='DenseUAV',
    notes='As implemented upstream this is Gem_heat: a learned softmax-weighted average over the '
          'N patch positions (one weight per patch), NOT the generalised-mean pooling of the '
          'GeM paper.  Kept unchanged.'))
register_head(HeadSpec(
    'LPN', '.LPN:LPN', 'denseuav', INPUT_VIT_TOKENS, OUTPUT_MULTI, aliases=('lpn',),
    origin='DenseUAV', notes='CLS branch + opt.block square-ring branches (needs a square patch grid).'))
register_head(HeadSpec(
    'LPN_CNN', '.LPN:LPN_CNN', 'denseuav', INPUT_CNN_MAP, OUTPUT_MULTI, origin='DenseUAV'))
register_head(HeadSpec(
    'FSRA', '.FSRA:FSRA', 'denseuav', INPUT_VIT_TOKENS, OUTPUT_MULTI, aliases=('fsra',),
    origin='DenseUAV',
    notes='CLS branch + opt.block heat-sorted segments.  The upstream code builds ClassBlock '
          'without num_bottleneck, so the embedding is ALWAYS 512-d whatever opt.num_bottleneck is.'))
register_head(HeadSpec(
    'FSRA_CNN', '.FSRA:FSRA_CNN', 'denseuav', INPUT_CNN_MAP, OUTPUT_MULTI, origin='DenseUAV'))
register_head(HeadSpec(
    'NetVLAD', '.NetVLAD:NetVLAD', 'denseuav', INPUT_VIT_TOKENS, OUTPUT_SINGLE, aliases=('netvlad',),
    origin='DenseUAV', notes='opt.block = number of clusters; needs a square patch grid.'))
# ------------------------------------------------------------------ user developed heads
register_head(HeadSpec(
    'RadialDecayRingHead', '.RadialDecayRingHead:RadialDecayRingHead', 'custom', INPUT_VIT_TOKENS,
    OUTPUT_MULTI, aliases=('radial', 'radial_main', 'radial_decay_ring'),
    origin='Dense_UAV_HCMUT-main',
    notes='Parameters: global_classifier, ring_classifiers[block], centres, log_width, log_decay. '
          'Gaussian ring * exp(-decay*r), normalised by its sum.'))

# ------------------------------------------------------------------ new geometry branch
register_head(HeadSpec(
    'LebesgueBuildingDescriptor', '..geometry.lebesgue_descriptor:LebesgueBuildingDescriptor', 'new',
    INPUT_BUILDING_MASK, OUTPUT_DESCRIPTOR, aliases=('lebesgue', 'lebesgue_building'),
    provides=('descriptor',), origin='new',
    notes='Parameter-free ring-sector Lebesgue integral of a building mask.  It is a retrieval-stage '
          'descriptor (input = building mask + anchor), it cannot replace the ViT head inside Model.'))

HYBRID_NAMES = ('hybrid', 'hybrid_lebesgue', 'vit_lebesgue', 'hybridvitlebesgue')


# --------------------------------------------------------------------------------------
# config helpers
# --------------------------------------------------------------------------------------
BACKBONE_ALIASES = {
    'vit_base_patch16_224': 'ViTB-224', 'vit-b': 'ViTB-224', 'vitb': 'ViTB-224', 'vit_b': 'ViTB-224',
    'vit_small_patch16_224': 'ViTS-224', 'vit-s': 'ViTS-224', 'vits': 'ViTS-224', 'vit_s': 'ViTS-224',
    'vit_small_patch16_384': 'ViTS-384',
    'deit_small_distilled_patch16_224': 'DeitS-224', 'deit_base_distilled_patch16_224': 'DeitB-224',
    'swin_base_patch4_window7_224': 'SwinB-224', 'convnext_tiny': 'Convnext-T',
    'pvt_v2_b2': 'Pvtv2b2', 'efficientnet_b2': 'EfficientNet-B2', 'efficientnet_b3': 'EfficientNet-B3',
}
BACKBONE_OUTPUT_KIND = {
    'ViTS-224': INPUT_VIT_TOKENS, 'ViTS-384': INPUT_VIT_TOKENS, 'ViTB-224': INPUT_VIT_TOKENS,
    'DeitS-224': INPUT_VIT_TOKENS, 'DeitB-224': INPUT_VIT_TOKENS,
    'SwinB-224': INPUT_SWIN_TOKENS, 'Swinv2S-256': INPUT_SWIN_TOKENS, 'Swinv2T-256': INPUT_SWIN_TOKENS,
    'resnet50': INPUT_CNN_MAP, 'RKNet': INPUT_CNN_MAP, 'senet': INPUT_CNN_MAP, 'Convnext-T': INPUT_CNN_MAP,
    'EfficientNet-B2': INPUT_CNN_MAP, 'EfficientNet-B3': INPUT_CNN_MAP, 'EfficientNet-B5': INPUT_CNN_MAP,
    'EfficientNet-B6': INPUT_CNN_MAP, 'vgg16': INPUT_CNN_MAP, 'cvt13': INPUT_CNN_MAP, 'Pvtv2b2': INPUT_CNN_MAP,
}


def canonical_backbone(name):
    return BACKBONE_ALIASES.get(str(name).lower(), name)


def list_heads(group=None):
    return [s.as_dict() for s in _HEADS.values() if group is None or s.group == group]


def head_names(include_aliases=False):
    if include_aliases:
        return sorted(_ALIASES.keys())
    return list(_HEADS.keys())


def resolve_head(name):
    """name or alias -> (HeadSpec, opt overrides).  Hybrid names are resolved by build_head."""
    key = str(name).lower()
    if key not in _ALIASES:
        raise NameError("head '{}' is not registered. Known heads: {} | aliases: {}".format(
            name, ', '.join(_HEADS.keys()), ', '.join(sorted(a for a in _ALIASES if a not in
                                                                {k.lower() for k in _HEADS}))))
    canonical, overrides = _ALIASES[key]
    return _HEADS[canonical], dict(overrides)


def is_hybrid_name(name):
    return str(name).lower() in HYBRID_NAMES


def _as_namespace(config):
    """Accept the legacy ``opt`` Namespace or a dict config ({'model': {...}, 'geometry': {...}})."""
    if isinstance(config, argparse.Namespace):
        return config
    if isinstance(config, dict):
        from tool.config import config_to_opt  # local import: tool.config has no torch dependency
        return config_to_opt(config, require_data=False)
    if hasattr(config, '__dict__'):
        return config
    raise TypeError("build_head expects an argparse.Namespace or a dict config, got {}".format(type(config)))


def check_backbone_compat(spec, opt):
    backbone = canonical_backbone(getattr(opt, 'backbone', '') or '')
    kind = BACKBONE_OUTPUT_KIND.get(backbone)
    if kind is None or spec.input_kind == INPUT_BUILDING_MASK:
        return
    if kind != spec.input_kind:
        raise ValueError(
            "head '{}' expects {} but backbone '{}' outputs {}. Pick a compatible head "
            "(e.g. SingleBranchCNN / FSRA_CNN / LPN_CNN for CNN maps, SingleBranchSwin for Swin).".format(
                spec.name, spec.input_kind, backbone, kind))


def build_head(config, allow_broken=False, check_compat=True):
    """Instantiate exactly ONE head.

    Returns the bare head module (``SingleBranch(opt)``, ``FSRA(opt)`` ...).  ``make_head`` in
    head.py wraps it in ``Head`` so that checkpoint keys stay ``head.head.*``.

    Hybrid ViT-Lebesgue: ``head: hybrid_lebesgue`` + ``hybrid_base_head: <any ViT head>``.
    The returned module IS the ViT head (same parameters, same keys); the parameter-free
    geometry descriptor is attached as the plain attribute ``geometry_descriptor`` and is
    used by the retrieval stage (late fusion), never by the training forward.
    """
    opt = _as_namespace(config)
    name = getattr(opt, 'head', None)
    if name is None:
        raise ValueError("config has no head (model.head / --head)")

    if is_hybrid_name(name):
        base = getattr(opt, 'hybrid_base_head', None)
        if not base or is_hybrid_name(base):
            raise ValueError("head '{}' needs model.hybrid_base_head = <ViT head name>".format(name))
        sub = copy.copy(opt)
        sub.head = base
        head = build_head(sub, allow_broken=allow_broken, check_compat=check_compat)
        # keep the opt of the caller consistent with what was really built
        for k in ('head_pool',):
            if hasattr(sub, k):
                setattr(opt, k, getattr(sub, k))
        opt.hybrid_base_head = sub.head
        from ..geometry.lebesgue_descriptor import LebesgueBuildingDescriptor
        geo = LebesgueBuildingDescriptor.from_config(getattr(opt, 'geometry', None) or {})
        object.__setattr__(head, 'geometry_descriptor', geo)   # NOT a submodule -> no new keys
        object.__setattr__(head, 'is_hybrid', True)
        return head

    spec, overrides = resolve_head(name)
    if spec.status != 'ok' and not allow_broken:
        raise NotImplementedError("head '{}' is registered but not usable: {}".format(spec.name, spec.notes))
    for k, v in overrides.items():
        setattr(opt, k, v)
    if spec.input_kind == INPUT_BUILDING_MASK:
        cls = spec.load_class()
        return cls.from_config(getattr(opt, 'geometry', None) or {})
    if check_compat:
        check_backbone_compat(spec, opt)
    opt.head_alias = str(name)
    opt.head = spec.name            # canonical name is what gets written to opts.yaml
    cls = spec.load_class()
    head = cls(opt)
    object.__setattr__(head, 'head_spec', spec)
    return head


def head_spec_of(opt_or_name):
    name = opt_or_name if isinstance(opt_or_name, str) else getattr(opt_or_name, 'head')
    if is_hybrid_name(name):
        base = getattr(opt_or_name, 'hybrid_base_head', None) if not isinstance(opt_or_name, str) else None
        if base is None:
            raise ValueError("hybrid head needs hybrid_base_head to resolve its spec")
        return resolve_head(base)[0]
    return resolve_head(name)[0]


# --------------------------------------------------------------------------------------
# output adapter
# --------------------------------------------------------------------------------------
def normalize_head_output(output):
    """Uniform view of what a head returned.

    Returns dict(logits=[Tensor...], embeddings=[Tensor [B,D]...], stacked=Tensor|None, multi_branch=bool)
    * single head            : logits=[cls], embeddings=[feat]
    * multi head (training)  : lists as returned
    * multi head (eval)      : embeddings = unbound parts of the stacked [B, D, P] tensor
    """
    import torch
    if not isinstance(output, (list, tuple)) or len(output) != 2:
        raise TypeError("a head must return [logits, embedding], got {}".format(type(output)))
    cls, feat = output
    logits = list(cls) if isinstance(cls, (list, tuple)) else [cls]
    stacked = None
    if isinstance(feat, (list, tuple)):
        embeddings = list(feat)
    elif torch.is_tensor(feat) and feat.dim() == 3:
        stacked = feat
        embeddings = list(feat.unbind(dim=-1))
    else:
        embeddings = [feat]
    return dict(logits=logits, embeddings=embeddings, stacked=stacked,
                multi_branch=len(embeddings) > 1 or isinstance(cls, (list, tuple)))


def retrieval_embedding(feat, block=None, mode='legacy'):
    """Embedding used for retrieval, from the eval-mode ``outputs[1]`` of a head.

    mode='legacy' reproduces test.py exactly: for a [B, D, P] tensor every part is L2-normalised
    and divided by sqrt(opt.block).  NOTE (upstream quirk, kept): FSRA / LPN / Radial heads
    return P = block + 1 parts, so the legacy vector has norm sqrt((block+1)/block), not 1.
    This only rescales all scores by a constant, the ranking is unaffected.
    mode='unit' divides by sqrt(P) so that the dot product is a true cosine in [-1, 1].
    """
    import torch
    if isinstance(feat, (list, tuple)):
        feat = torch.stack(list(feat), dim=-1)
    if feat.dim() == 3:
        parts = feat.size(-1)
        denom = float(block) if (mode == 'legacy' and block) else float(parts)
        fnorm = torch.norm(feat, p=2, dim=1, keepdim=True) * (denom ** 0.5)
        return feat.div(fnorm.expand_as(feat)).reshape(feat.size(0), -1)
    fnorm = torch.norm(feat, p=2, dim=1, keepdim=True)
    return feat.div(fnorm.expand_as(feat))
