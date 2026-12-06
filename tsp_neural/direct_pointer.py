"""Cached constructive pointer network for Project 2's independent model."""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class PointerCache(NamedTuple):
    points: torch.Tensor
    nodes: torch.Tensor
    keys: torch.Tensor
    views: int


class DirectPointer(nn.Module):
    """Encode geometry once per view, then rank every still-available city."""

    def __init__(self, regions=16, width=128):
        super().__init__()
        if regions < 0 or width < 1:
            raise ValueError("Expected nonnegative region count and positive embedding width")
        self.regions = regions
        self.width = width
        self.city = nn.Sequential(nn.Linear(2, width), nn.GELU(), nn.Linear(width, width))
        self.contextualize = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(),
                                           nn.Linear(width, width))
        self.node_norm = nn.LayerNorm(width)
        self.key = nn.Linear(width, width, bias=False)
        self.query = nn.Sequential(nn.Linear(width * 3 + 1, width), nn.GELU(),
                                   nn.Linear(width, width))
        # Both ablations start with the same trainable local distance preference.
        self.distance_log_weight = nn.Parameter(torch.zeros(()))
        if regions:
            self.region_queries = nn.Parameter(torch.empty(regions, width))
            nn.init.normal_(self.region_queries, std=0.5)

    def prepare(self, points):
        """Encode [B,N,2] or [B,8,N,2] for scoring any number of prefixes."""
        if points.ndim not in (3, 4) or points.size(-1) != 2 or not points.is_floating_point():
            raise ValueError("Expected a floating point batch of two-dimensional coordinates")
        views = points.size(1) if points.ndim == 4 else 1
        if points.ndim == 4 and views != 8:
            raise ValueError("Fused scoring requires eight coordinate views")
        points = points.reshape(-1, points.size(-2), 2).float()
        shifted = points - points.amin(dim=1, keepdim=True)
        points = shifted / shifted.amax(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        nodes = self.city(points)
        if self.regions:
            scale = math.sqrt(self.width)
            assignments = nodes @ self.region_queries.t() / scale
            regions = assignments.softmax(dim=1).transpose(1, 2) @ nodes
            local_context = assignments.softmax(dim=2) @ regions
        else:
            local_context = nodes.mean(dim=1, keepdim=True).expand_as(nodes)
        nodes = self.node_norm(nodes + self.contextualize(torch.cat((nodes, local_context), dim=-1)))
        return PointerCache(points, nodes, self.key(nodes), views)

    def logits(self, cache, available, start, current, previous, *, fused=False):
        """Return logits in available-city order without selecting or modifying a tour."""
        if fused != (cache.views == 8):
            raise ValueError("The view dimensions must match the requested fusion mode")
        if available.ndim != 2 or available.size(1) == 0:
            raise ValueError("Expected a nonempty candidate set for each graph")
        batch_size = available.size(0)
        if cache.nodes.size(0) != batch_size * cache.views:
            raise ValueError("Prefix batch and encoded graphs differ")
        if fused:
            available = available.repeat_interleave(cache.views, dim=0)
            start = start.repeat_interleave(cache.views)
            current = current.repeat_interleave(cache.views)
        batch = torch.arange(cache.nodes.size(0), device=cache.nodes.device)
        candidates = cache.nodes[batch[:, None], available]
        fraction = candidates.new_full((len(batch), 1), available.size(1) / cache.nodes.size(1))
        context = torch.cat((cache.nodes[batch, start], cache.nodes[batch, current],
                             candidates.mean(dim=1), fraction), dim=1)
        query = self.query(context)
        keys = cache.keys[batch[:, None], available]
        scores = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.width)
        offsets = cache.points[batch[:, None], available] - cache.points[batch, current, None]
        distances = torch.linalg.vector_norm(offsets, dim=-1) * math.sqrt(cache.nodes.size(1))
        scores = scores.float() - F.softplus(self.distance_log_weight) * distances
        if fused:
            return scores.reshape(batch_size, cache.views, -1).sum(dim=1)
        return scores
