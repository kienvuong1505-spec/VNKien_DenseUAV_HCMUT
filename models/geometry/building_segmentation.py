# -*- coding: utf-8 -*-
"""BuildingSegmenter.

    seg = BuildingSegmenter(backend='hf_segformer', model_id='<org>/<name>', revision='<commit>', building_index=1)
    out = seg(image)                 # image: Tensor [B, 3, H, W], RGB in [0, 1]
    out['building_probability']      # [B, 1, H, W] float in [0, 1]   (soft mask)
    out['building_binary_mask']      # [B, 1, H, W] {0, 1}
    out['confidence']                # [B]  mean |2p - 1|

backends
    hf_segformer  HuggingFace ``SegformerForSemanticSegmentation`` (default: SegFormer-B2
                  fine-tuned on LoveDA: ``wu-pr-gw/segformer-b2-finetuned-with-LoveDA``,
                  classes Ignore/Background/Building/Road/Water/Barren/Forest/Agricultural ->
                  building_index auto-resolved from ``building_label='building'``).
    custom        ``factory: "package.module:function"`` returning ``fn(image [B,3,H,W] in [0,1]) ->
                  building probability [B,1,H,W]`` (e.g. mmseg wrapper or custom torch module).
    heuristic     classical colour rule (non-vegetation, low saturation).  NOT a building
                  segmenter: roads, plazas and bare ground are also selected.  It exists to smoke-test
                  the pipeline end to end; ``validated`` is forced to False and every cache written
                  from it is stamped accordingly.
The numpy function ``heuristic_builtup_probability`` works without torch.

A checkpoint is never assumed to be good: ``validated`` must be set by you after looking at
``scripts/visualize_geometry.py`` output on BOTH domains (UAV and satellite).
"""
from __future__ import division, print_function

import importlib

import cv2
import numpy as np

try:  # torch is optional for the numpy heuristic
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None
    _HAS_TORCH = False

    class nn(object):  # minimal stub so that the class below can be defined
        class Module(object):
            def __init__(self, *a, **k):
                pass

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------------------
# heuristic (numpy) -- pipeline smoke test only
# --------------------------------------------------------------------------------------
def heuristic_builtup_probability(img_bgr, exg_thr=0.04, exg_k=0.02, sat_thr=0.22, sat_k=0.06,
                                  dark_thr=0.10, dark_k=0.03, smooth_sigma=2.0):
    """Soft "built-up / impervious" score in [0, 1] from colour only.

        p = sigmoid((exg_thr - ExG)/exg_k) * sigmoid((sat_thr - S)/sat_k) * sigmoid((V - dark_thr)/dark_k)

    ExG = 2g - r - b on chromaticity coordinates (vegetation index), S/V from HSV.
    This is NOT building segmentation (see module docstring).
    """
    img = np.asarray(img_bgr, dtype=np.float32) / 255.0
    b, g, r = img[..., 0], img[..., 1], img[..., 2]
    s = b + g + r + 1e-6
    exg = (2 * g - r - b) / s
    mx = img.max(axis=2)
    mn = img.min(axis=2)
    sat = (mx - mn) / (mx + 1e-6)
    sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))  # noqa: E731
    p = sig((exg_thr - exg) / exg_k) * sig((sat_thr - sat) / sat_k) * sig((mx - dark_thr) / dark_k)
    if smooth_sigma and smooth_sigma > 0:
        p = cv2.GaussianBlur(p.astype(np.float32), (0, 0), float(smooth_sigma))
    return np.clip(p, 0.0, 1.0).astype(np.float32)


def binarize(prob, threshold=0.5):
    return (np.asarray(prob) >= threshold).astype(np.uint8)


SEGFORMER_LOVEDA_DEFAULT_ID = 'wu-pr-gw/segformer-b2-finetuned-with-LoveDA'


# --------------------------------------------------------------------------------------
# torch module
# --------------------------------------------------------------------------------------
class BuildingSegmenter(nn.Module):
    def __init__(self, backend='hf_segformer', model_id=None, revision=None, building_index=None,
                 building_label='building', threshold=0.5, input_size=512, validated=False, factory=None,
                 local_files_only=False, heuristic=None, **unused):
        if not _HAS_TORCH:
            raise ImportError("BuildingSegmenter needs torch (the numpy heuristic does not)")
        super(BuildingSegmenter, self).__init__()
        if backend == 'hf_segformer' and not model_id:
            model_id = SEGFORMER_LOVEDA_DEFAULT_ID
        self.backend = backend
        self.threshold = float(threshold)
        self.input_size = int(input_size) if input_size else None
        self.validated = bool(validated) and backend != 'heuristic'
        self.heuristic_cfg = dict(heuristic or {})
        self.info = dict(backend=backend, model_id=model_id, revision=revision, validated=self.validated)
        self.model = None
        self.building_index = building_index
        if backend == 'hf_segformer':
            try:
                from transformers import SegformerForSemanticSegmentation
            except ImportError:
                raise ImportError("backend hf_segformer needs: pip install transformers")
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                model_id, revision=revision, local_files_only=local_files_only)
            id2label = getattr(self.model.config, 'id2label', None) or {}
            if self.building_index is None:
                hits = [int(i) for i, n in id2label.items() if building_label.lower() in str(n).lower()]
                if len(hits) != 1:
                    raise ValueError("cannot find a unique '{}' class in id2label={} -> set "
                                     "segmentation.building_index explicitly".format(building_label, id2label))
                self.building_index = hits[0]
            self.info.update(id2label={int(k): str(v) for k, v in id2label.items()},
                             building_index=int(self.building_index),
                             commit=getattr(self.model.config, '_commit_hash', None))
            self.register_buffer('mean', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
            self.register_buffer('std', torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        elif backend == 'custom':
            if not factory or ':' not in factory:
                raise ValueError("backend custom needs segmentation.factory = 'module:function'")
            mod, fn = factory.split(':')
            self.model = getattr(importlib.import_module(mod), fn)()
            self.info['factory'] = factory
        elif backend == 'heuristic':
            self.info['note'] = 'classical colour heuristic - NOT a validated building segmenter'
        else:
            raise ValueError("segmentation.backend must be hf_segformer | custom | heuristic")

    @classmethod
    def from_config(cls, cfg=None):
        return cls(**dict(cfg or {}))

    @torch.no_grad() if _HAS_TORCH else (lambda f: f)
    def forward(self, image):
        if image.dim() != 4 or image.size(1) != 3:
            raise ValueError("image must be [B, 3, H, W] RGB in [0, 1], got {}".format(tuple(image.shape)))
        B, _, H, W = image.shape
        if self.backend == 'heuristic':
            probs = []
            for x in image:
                bgr = (x.permute(1, 2, 0).flip(-1).clamp(0, 1) * 255.0).byte().cpu().numpy()
                probs.append(torch.from_numpy(heuristic_builtup_probability(bgr, **self.heuristic_cfg)))
            prob = torch.stack(probs, 0).unsqueeze(1).to(image.device)
        else:
            x = image
            if self.input_size and (H != self.input_size or W != self.input_size):
                x = F.interpolate(x, size=(self.input_size, self.input_size), mode='bilinear', align_corners=False)
            if self.backend == 'hf_segformer':
                if x.is_cuda:
                    with torch.amp.autocast('cuda'):
                        logits = self.model(pixel_values=(x - self.mean) / self.std).logits
                else:
                    logits = self.model(pixel_values=(x - self.mean) / self.std).logits
                logits = F.interpolate(logits.float(), size=(H, W), mode='bilinear', align_corners=False)
                if logits.size(1) == 1:
                    prob = torch.sigmoid(logits)
                else:
                    prob = torch.softmax(logits, dim=1)[:, int(self.building_index)].unsqueeze(1)
            else:
                prob = self.model(x)
                if prob.dim() == 3:
                    prob = prob.unsqueeze(1)
                prob = F.interpolate(prob.float(), size=(H, W), mode='bilinear', align_corners=False)
        prob = prob.float().clamp(0.0, 1.0)
        binary = (prob >= self.threshold).to(prob.dtype)
        confidence = (2.0 * prob - 1.0).abs().mean(dim=(1, 2, 3))
        return dict(building_probability=prob, building_binary_mask=binary, confidence=confidence)
