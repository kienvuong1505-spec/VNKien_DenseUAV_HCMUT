import torch.nn as nn
from .Backbone.backbone import make_backbone
from .Head.head import make_head
import os
import torch


def _torch_load(path):
    """torch.load for our own trusted checkpoints (torch>=2.6 defaults to weights_only=True)."""
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:  # torch < 1.13 has no weights_only argument
        return torch.load(path, map_location='cpu')


def extract_state_dict(obj):
    """Accept a raw state_dict (original net_XXX.pth) or a dict checkpoint {'model': ...}."""
    if isinstance(obj, dict):
        for key in ('model', 'state_dict', 'model_state_dict', 'net'):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    if not isinstance(obj, dict):
        raise TypeError("checkpoint does not contain a state_dict")
    out = {}
    for k, v in obj.items():
        if not torch.is_tensor(v):
            continue
        if k.startswith('module.'):
            k = k[len('module.'):]
        out[k] = v
    # a bare timm backbone state_dict (e.g. 'cls_token', 'blocks.0...') -> prefix it
    if out and not any(k.startswith(('backbone.', 'head.')) for k in out) and \
            any(k.startswith(('patch_embed.', 'cls_token', 'blocks.', 'pos_embed')) for k in out):
        out = {'backbone.backbone.' + k: v for k, v in out.items()}
    return out


def _embed_dim_of(sd):
    for key in ('backbone.backbone.cls_token', 'backbone.backbone.pos_embed'):
        if key in sd:
            return int(sd[key].shape[-1])
    key = 'backbone.backbone.patch_embed.proj.weight'
    if key in sd:
        return int(sd[key].shape[0])
    return None


class Model(nn.Module):
    def __init__(self, opt):
        super().__init__()
        self.backbone = make_backbone(opt)
        opt.in_planes = self.backbone.output_channel
        # token layout of ViT-like backbones (no hard-coded N)
        bb = self.backbone.backbone
        opt.num_prefix_tokens = int(getattr(bb, 'num_prefix_tokens', 1) or 1)
        grid = getattr(getattr(bb, 'patch_embed', None), 'grid_size', None)
        opt.patch_grid = [int(g) for g in grid] if grid is not None else None
        self.head = make_head(opt)
        self.opt = opt

    def forward(self, drone_image, satellite_image):
        if drone_image is None:
            drone_res = None
        else:
            drone_features = self.backbone(drone_image)
            drone_res = self.head(drone_features)
        if satellite_image is None:
            satellite_res = None
        else:
            satellite_features = self.backbone(satellite_image)
            satellite_res = self.head(satellite_features)

        return drone_res,satellite_res

    def load_params(self, load_from, strict_backbone=True, verbose=True):
        """Partial loading for fine-tuning, with an explicit report.

        * refuses a checkpoint whose backbone width differs (e.g. ViT-S 384 -> ViT-B 768);
        * loads only tensors whose name AND shape match, reports the rest.
        """
        pretran_model = extract_state_dict(_torch_load(load_from))
        model2_dict = self.state_dict()
        ck_dim = _embed_dim_of(pretran_model)
        my_dim = _embed_dim_of(model2_dict)
        if strict_backbone and ck_dim is not None and my_dim is not None and ck_dim != my_dim:
            raise ValueError(
                "Incompatible checkpoint {}: backbone embed_dim {} but model ({}) has {}. "
                "Refusing to load (e.g. ViT-S -> ViT-B).".format(load_from, ck_dim, self.opt.backbone, my_dim))
        state_dict, shape_mismatch, unexpected = {}, [], []
        for k, v in pretran_model.items():
            if k not in model2_dict:
                unexpected.append(k)
            elif v.size() != model2_dict[k].size():
                shape_mismatch.append((k, tuple(v.shape), tuple(model2_dict[k].shape)))
            else:
                state_dict[k] = v
        missing = [k for k in model2_dict if k not in state_dict]
        n_bb = sum(1 for k in state_dict if k.startswith('backbone.'))
        n_bb_total = sum(1 for k in model2_dict if k.startswith('backbone.'))
        model2_dict.update(state_dict)
        self.load_state_dict(model2_dict)
        report = dict(checkpoint=os.path.abspath(load_from), ckpt_tensors=len(pretran_model),
                      loaded=len(state_dict), loaded_backbone=n_bb, backbone_total=n_bb_total,
                      shape_mismatch=len(shape_mismatch), unexpected=len(unexpected),
                      missing_in_ckpt=len(missing), ckpt_embed_dim=ck_dim, model_embed_dim=my_dim)
        if verbose:
            print("[load_from] {}".format(load_from))
            print("[load_from] loaded {}/{} model tensors ({} / {} backbone) | shape mismatch {} | "
                  "not in model {} | not in ckpt {}".format(
                      len(state_dict), len(model2_dict), n_bb, n_bb_total, len(shape_mismatch),
                      len(unexpected), len(missing)))
            for k, a, b in shape_mismatch[:20]:
                print("    shape mismatch (skipped): {} ckpt{} vs model{}".format(k, a, b))
            for k in unexpected[:10]:
                print("    not in model (skipped): {}".format(k))
            for k in missing[:10]:
                print("    kept initialisation: {}".format(k))
        self.load_report = report
        return report


def make_model(opt):
    model = Model(opt)
    load_from = getattr(opt, 'load_from', '') or ''
    if load_from and load_from not in ('no', 'none', 'None') and not os.path.exists(load_from):
        raise FileNotFoundError("--load_from checkpoint not found: {}".format(load_from))
    if os.path.exists(load_from):
        model.load_params(load_from)
    return model
