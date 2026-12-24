"""Distance-aware regularization for nearby satellite locations."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ContinuousLoss(nn.Module):
    def __init__(self, alpha=0.01, radius_m=60.0):
        super().__init__()
        if alpha < 0 or radius_m <= 0:
            raise ValueError('alpha must be nonnegative and radius_m positive')
        self.alpha = alpha
        self.radius_m = radius_m
        self.last_pair_count = 0

    def forward(self, features, lonlat):
        if isinstance(features, list):
            embedding = torch.cat([F.normalize(part.float(), dim=1) for part in features], dim=1)
        else:
            embedding = features.float().flatten(1)
        embedding = F.normalize(embedding, dim=1)
        # Keep GPS subtraction in float64: float32 rounds several metres at
        # East Asian longitudes (~120 deg E) in DenseUAV.
        lonlat = lonlat.to(device=embedding.device, dtype=torch.float64)
        lon = lonlat[:, 0] * (math.pi / 180)
        lat = lonlat[:, 1] * (math.pi / 180)
        mean_lat = (lat[:, None] + lat[None, :]) / 2
        east = (lon[:, None] - lon[None, :]) * torch.cos(mean_lat) * 6378137.0
        north = (lat[:, None] - lat[None, :]) * 6378137.0
        distance = torch.sqrt(east.square() + north.square())
        pairs = torch.triu((distance > 1.0) & (distance <= self.radius_m), diagonal=1)
        self.last_pair_count = int(pairs.sum().item())
        if not self.last_pair_count:
            return embedding.sum() * 0
        feature_distance = torch.cdist(embedding, embedding, p=2)[pairs]
        target = (self.alpha * distance[pairs]).clamp(max=2.0).to(feature_distance.dtype)
        return F.mse_loss(feature_distance, target)
