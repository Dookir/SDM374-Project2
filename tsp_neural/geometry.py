"""Learned residual scores for full-tour construction."""
from contextlib import nullcontext

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from .construction_data import sha256
from .direct_sil import DirectSIL
from .model import load_checkpoint


def local_scales(points):
    """Distance to the eighth other city, or to the farthest if fewer exist."""
    rank = min(9, points.shape[1])
    return np.stack([cKDTree(row).query(row, k=[rank])[0][:, 0] for row in points])


class GeometryHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(6, 64), nn.ReLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, points, scales, start, previous, current, candidates):
        batch = torch.arange(len(points), device=points.device)
        origin = points[batch, current]
        options = points[batch[:, None], candidates]
        direction = options - origin[:, None]
        length = torch.linalg.vector_norm(direction, dim=-1)
        incoming = origin - points[batch, previous]
        incoming_length = torch.linalg.vector_norm(incoming, dim=-1)
        cosine = (direction * incoming[:, None]).sum(dim=-1)
        cosine = (cosine / (length * incoming_length[:, None]).clamp_min(1e-12)).clamp(-1, 1)
        from_start = torch.linalg.vector_norm(options - points[batch, start, None], dim=-1)
        origin_scale = scales[batch, current, None].clamp_min(1e-6)
        option_scale = scales[batch[:, None], candidates].clamp_min(1e-6)
        remaining = torch.full_like(length, candidates.size(1) / points.size(1))
        features = torch.stack((
            length, (length / origin_scale).log1p(), (length / option_scale).log1p(),
            from_start, cosine, remaining,
        ), dim=-1)
        return self.layers(features).squeeze(-1)


class GeometrySIL(DirectSIL):
    def __init__(self, checkpoint, head):
        super().__init__(checkpoint)
        state = load_checkpoint(head)
        if state["sil_sha256"] != sha256(checkpoint):
            raise ValueError("Existing geometry head belongs to a different checkpoint")
        self.geometry = GeometryHead()
        self.geometry.load_state_dict(state["geometry"])

    def prepare(self, points):
        scales = local_scales(points.cpu().numpy())
        return super().prepare(points), points, torch.as_tensor(scales, device=points.device, dtype=points.dtype)

    def logits(self, cache, available, start, current, previous, *, fused=False):
        encoded, points, scales = cache
        scores = super().logits(encoded, available, start, current, previous, fused=fused)
        context = torch.autocast("cuda", enabled=False) if points.is_cuda else nullcontext()
        with context:
            return scores.float() + self.geometry(points, scales, start, previous, current, available)
