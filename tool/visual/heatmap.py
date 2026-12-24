# -*- coding: utf-8 -*-
"""Backbone patch-token heatmap and RadialDecayRingHead spatial pooling visualization.

Supports any Vision Transformer (ViT-S/16, ViT-B/16) or CNN model trained in
DenseUAV_unified (SingleBranch, FSRA, LPN, RadialDecayRingHead).

Example CLI usage:
    python tool/visual/heatmap.py \
        --config configs/vit_radial.yaml \
        --checkpoint results/M4/best.pth \
        --data_root ../DenseUAV_data/DenseUAV \
        --classes 002256,002450 \
        --out results/heatmaps
"""
from __future__ import division, print_function

import argparse
import math
import os
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tool.config import load_config, config_to_opt, is_legacy_flat  # noqa: E402
from tool.utils import load_network  # noqa: E402

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_eval_transform(height=224, width=224):
    return transforms.Compose([
        transforms.Resize((int(height), int(width)), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def normalize_map(arr, eps=1e-12):
    arr = np.asarray(arr, dtype=np.float64)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo <= eps:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def load_unified_model(config_path, checkpoint_path, device=None):
    """Build a DenseUAV_unified model from YAML/JSON config and load trained weights."""
    cfg = load_config(config_path)
    if is_legacy_flat(cfg):
        opt = argparse.Namespace(**cfg)
    else:
        opt = config_to_opt(cfg, require_data=False, defaults=True)
    if not hasattr(opt, 'nclasses') or not getattr(opt, 'nclasses', None):
        opt.nclasses = 2256
    opt.checkpoint = checkpoint_path
    model = load_network(opt)
    dev = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    model = model.eval().to(dev)
    return model, opt, dev


@torch.no_grad()
def extract_patch_heatmap(model, img_tensor, reduction='mean'):
    """Extract spatial backbone activation map and optional head region weights.

    Args:
        model: trained ``models.taskflow.Model`` instance in eval mode.
        img_tensor: normalized image tensor ``[1, 3, H, W]``.
        reduction: ``'mean'`` (matches FSRA/DenseUAV original heatmap) or ``'l2'``.

    Returns:
        dict with:
            ``heatmap``      : ``[H_p, W_p]`` float32 normalized to ``[0, 1]``
            ``raw_heatmap``  : ``[H_p, W_p]`` float32 unnormalized activation
            ``ring_masks``   : ``[K, H_p, W_p]`` float32 if head has ``radial_masks`` else ``None``
            ``fsra_bins``    : ``[H_p, W_p]`` int64 region index ``(0..K-1)`` if K>=2
    """
    dev = next(model.parameters()).device
    x = img_tensor.to(dev)
    tokens = model.backbone(x)

    ring_masks = None
    if tokens.ndim == 3:
        n_prefix = int(getattr(getattr(model, 'opt', None), 'num_prefix_tokens', 1) or 1)
        patches = tokens[:, n_prefix:, :]  # [1, N, C]
        side = int(math.isqrt(patches.size(1)))
        if side * side != patches.size(1):
            raise ValueError("Patch tokens ({}) do not form a square grid".format(patches.size(1)))
        grid = patches[0].reshape(side, side, -1)
        head_impl = getattr(model.head, 'head', model.head)
        if hasattr(head_impl, 'radial_masks'):
            rm = head_impl.radial_masks(side, tokens.device, torch.float32)
            ring_masks = rm.reshape(-1, side, side).detach().cpu().numpy().astype(np.float32)
    elif tokens.ndim == 4:
        # CNN feature map [1, C, H_p, W_p]
        grid = tokens[0].permute(1, 2, 0).contiguous()
        side = grid.size(0)
    else:
        raise ValueError("Unsupported backbone output shape: {}".format(tuple(tokens.shape)))

    if reduction == 'mean':
        raw = grid.mean(dim=-1)
    elif reduction == 'l2':
        raw = torch.norm(grid, p=2, dim=-1)
    else:
        raise ValueError("reduction must be 'mean' or 'l2'")

    raw_np = raw.detach().cpu().numpy().astype(np.float32)
    norm_np = normalize_map(raw_np)

    block = int(getattr(getattr(model, 'opt', None), 'block', 2) or 2)
    flat_order = np.argsort(-raw_np.ravel(), kind='stable')
    fsra_bins = np.zeros(raw_np.size, dtype=np.int64)
    splits = np.array_split(flat_order, max(1, block))
    for b_idx, idxs in enumerate(splits):
        fsra_bins[idxs] = b_idx
    fsra_bins = fsra_bins.reshape(raw_np.shape)

    return dict(
        heatmap=norm_np,
        raw_heatmap=raw_np,
        ring_masks=ring_masks,
        fsra_bins=fsra_bins,
    )


def overlay_heatmap(rgb_img, heatmap_2d, alpha=0.45, colormap=cv2.COLORMAP_JET):
    """Resize a 2D heatmap in [0, 1] to ``rgb_img`` size and blend in RGB."""
    rgb = np.asarray(rgb_img, dtype=np.uint8)
    h, w = rgb.shape[:2]
    hm = normalize_map(heatmap_2d)
    hm_up = cv2.resize(hm, (w, h), interpolation=cv2.INTER_CUBIC)
    hm_up = np.clip(hm_up, 0.0, 1.0)
    color_bgr = cv2.applyColorMap(np.uint8(255.0 * hm_up), colormap)
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - float(alpha)) * rgb.astype(np.float32) + float(alpha) * color_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def render_single_pair_figure(cls_id, uav_rgb, sat_rgb, uav_out, sat_out, out_path, model_label='ViT-B + RDR-Head'):
    """Save a 2x4 figure (UAV & Satellite): RGB, Backbone Heatmap, Ring 1 Weighted, Ring 2 Weighted."""
    has_rings = uav_out['ring_masks'] is not None and uav_out['ring_masks'].shape[0] >= 2
    ncols = 4 if has_rings else 3
    fig, axes = plt.subplots(2, ncols, figsize=(3.4 * ncols, 6.4), dpi=300)

    for row, (view_name, rgb, info) in enumerate([
        ('UAV Query', uav_rgb, uav_out),
        ('Satellite Gallery', sat_rgb, sat_out),
    ]):
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title('{} ({})'.format(view_name, cls_id), fontsize=10, fontweight='bold')
        axes[row, 0].axis('off')

        ov_all = overlay_heatmap(rgb, info['heatmap'], alpha=0.46)
        axes[row, 1].imshow(ov_all)
        axes[row, 1].set_title('Backbone Heatmap (14x14)', fontsize=10)
        axes[row, 1].axis('off')

        if has_rings:
            for k in range(2):
                weighted = normalize_map(
                    np.maximum(info['heatmap'], 0.05) * normalize_map(info['ring_masks'][k])
                )
                ov_ring = overlay_heatmap(rgb, weighted, alpha=0.48)
                axes[row, 2 + k].imshow(ov_ring)
                axes[row, 2 + k].set_title('RDR-Head Ring {}'.format(k + 1), fontsize=10)
                axes[row, 2 + k].axis('off')
        else:
            axes[row, 2].imshow(info['fsra_bins'], cmap='coolwarm')
            axes[row, 2].set_title('FSRA Sorted Regions', fontsize=10)
            axes[row, 2].axis('off')

    fig.suptitle('Spatial Activation & Radial Pooling — {}'.format(model_label), fontsize=11.5, fontweight='bold')
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description='Visualize ViT backbone heatmaps and RDR-Head rings on DenseUAV.')
    parser.add_argument('--config', default='configs/vit_radial.yaml', help='Config YAML or opts.yaml path')
    parser.add_argument('--checkpoint', required=True, help='Path to trained .pth checkpoint')
    parser.add_argument('--data_root', required=True, help='DenseUAV root containing test/query_drone & gallery_satellite')
    parser.add_argument('--classes', default='002256,002450', help='Comma-separated class IDs')
    parser.add_argument('--uav_altitude', default='H90.JPG', help='UAV query filename (H80.JPG, H90.JPG, H100.JPG)')
    parser.add_argument('--sat_name', default='H90.tif', help='Satellite gallery filename (e.g. H90.tif)')
    parser.add_argument('--reduction', default='mean', choices=['mean', 'l2'])
    parser.add_argument('--out', default='results/heatmaps', help='Output directory')
    args = parser.parse_args(argv)

    model, opt, _ = load_unified_model(args.config, args.checkpoint)
    tf = build_eval_transform(getattr(opt, 'h', 224), getattr(opt, 'w', 224))
    os.makedirs(args.out, exist_ok=True)

    for cls_id in [c.strip() for c in args.classes.split(',') if c.strip()]:
        uav_path = os.path.join(args.data_root, 'test', 'query_drone', cls_id, args.uav_altitude)
        sat_path = os.path.join(args.data_root, 'test', 'gallery_satellite', cls_id, args.sat_name)
        if not os.path.isfile(uav_path) or not os.path.isfile(sat_path):
            raise FileNotFoundError("Missing pair for {}: {} or {}".format(cls_id, uav_path, sat_path))
        uav_pil = Image.open(uav_path).convert('RGB')
        sat_pil = Image.open(sat_path).convert('RGB')
        uav_rgb = np.asarray(uav_pil.resize((224, 224), Image.BICUBIC), dtype=np.uint8)
        sat_rgb = np.asarray(sat_pil.resize((224, 224), Image.BICUBIC), dtype=np.uint8)

        uav_out = extract_patch_heatmap(model, tf(uav_pil).unsqueeze(0), reduction=args.reduction)
        sat_out = extract_patch_heatmap(model, tf(sat_pil).unsqueeze(0), reduction=args.reduction)

        out_file = os.path.join(args.out, 'heatmap_{}.png'.format(cls_id))
        label = '{} + {}'.format(getattr(opt, 'backbone', 'ViT'), getattr(opt, 'head', 'Head'))
        render_single_pair_figure(cls_id, uav_rgb, sat_rgb, uav_out, sat_out, out_file, model_label=label)
        print("Saved:", out_file)


if __name__ == '__main__':
    main()
