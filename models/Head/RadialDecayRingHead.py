"""Learnable, smooth radial pooling for ViT patch tokens.

The spatial mask acts on image patches. It does not inherit the mathematical
continuity theorem for the polygon descriptor in the Feature 1 paper.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .utils import ClassBlock


class RadialDecayRingHead(nn.Module):
    def __init__(self, opt):
        super().__init__()
        if opt.block < 1:
            raise ValueError('RadialDecayRingHead needs at least one ring')
        self.block = opt.block
        self.global_classifier = ClassBlock(
            opt.in_planes, opt.nclasses, opt.droprate,
            num_bottleneck=opt.num_bottleneck)
        self.ring_classifiers = nn.ModuleList([
            ClassBlock(opt.in_planes, opt.nclasses, opt.droprate,
                       num_bottleneck=opt.num_bottleneck)
            for _ in range(self.block)
        ])
        # Ordered ring centres and positive widths/decay, all trainable.
        self.centres = nn.Parameter(torch.logit(torch.linspace(0.2, 0.8, self.block)))
        self.log_width = nn.Parameter(torch.full((self.block,), -1.0))
        self.log_decay = nn.Parameter(torch.zeros(self.block))

    def radial_masks(self, side, device, dtype):
        axis = torch.linspace(-1, 1, side, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(axis, axis, indexing='ij')
        radius = torch.sqrt(xx.square() + yy.square()).flatten() / math.sqrt(2)
        centres = torch.sort(torch.sigmoid(self.centres)).values.to(dtype)
        widths = (F.softplus(self.log_width) + 0.03).to(dtype)
        decay = F.softplus(self.log_decay).to(dtype)
        masks = torch.exp(-0.5 * ((radius[None] - centres[:, None]) /
                                  widths[:, None]).square() - decay[:, None] * radius[None])
        return masks / masks.sum(dim=1, keepdim=True).clamp_min(1e-12)

    def forward(self, tokens):
        if tokens.ndim != 3:
            raise ValueError('Expected ViT tokens with shape [batch, tokens, channels]')
        patches = tokens[:, 1:]
        side = math.isqrt(patches.shape[1])
        if side * side != patches.shape[1]:
            raise ValueError('ViT patch tokens must form a square grid')
        masks = self.radial_masks(side, tokens.device, tokens.dtype)
        pooled = torch.einsum('bpc,kp->bkc', patches, masks)
        branches = [self.global_classifier(tokens[:, 0])]
        branches.extend(classifier(pooled[:, index])
                        for index, classifier in enumerate(self.ring_classifiers))
        logits = [item[0] for item in branches]
        embeddings = [item[1] for item in branches]
        if self.training:
            return logits, embeddings
        return logits, torch.stack(embeddings, dim=-1)
