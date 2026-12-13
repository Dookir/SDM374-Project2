"""Local-scale residual for D24. The decoder only appends unvisited cities."""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoints import load_checkpoint, sha256
from .deep_decoder import DeepDecoder, DEEP_ASSETS

BASE = "deep-d24-w128"
FORMAT = "d24-scale-v1"
ARMS = ("hidden", "scale")
FEATURES = 16


class Neighborhood(NamedTuple):
    neighbors: torch.Tensor
    radius: torch.Tensor
    log_aspect: torch.Tensor
    gain: torch.Tensor


def neighborhood(points):
    """Isotropic unit-box coordinates. The candidate set remains unrestricted."""
    batch, n, _ = points.shape
    if n < 3:
        raise ValueError("At least three cities required")
    # Chunk over queries to avoid retaining [batch, n, n] in inference.
    k = min(32, n - 1)
    neighbors, radii = [], []
    chunk = max(1, 8_000_000 // (batch * n))
    for offset in range(0, n, chunk):
        part = points[:, offset:offset + chunk]
        d = torch.cdist(part, points, compute_mode="donot_use_mm_for_euclid_dist")
        q = torch.arange(part.size(1), device=d.device)
        d[:, q, q + offset] = float("inf")
        values, indices = d.topk(k, dim=-1, sorted=True, largest=False)
        neighbors.append(indices)
        radii.append(values[:, :, min(8, k)-1].clamp_min(1e-6))
    r = torch.cat(radii, 1)
    x, y = (points - points.mean(1, keepdim=True)).unbind(-1)
    xx, yy, xy = (x*x).mean(1), (y*y).mean(1), (x*y).mean(1)
    trace = xx + yy
    diff = ((xx-yy).square() + 4*xy.square()).sqrt()
    aspect = .5 * ((trace + diff).clamp_min(1e-8).log() -
                   (trace - diff).clamp_min(1e-8).log())
    # Typical uniform spacing solves pi * r^2 * n = k. Fade out the residual
    # on unit-square-like point clouds. Neither IDs nor family labels enter this gate.
    spacing = r.median(1).values * math.sqrt(n * math.pi / min(8, k))
    gain = ((.85 - spacing) / .5).clamp(0, 1)
    return Neighborhood(torch.cat(neighbors, 1), r, aspect.clamp(0, 6), gain[:, None])


def geometry(points, context, available, start, current, previous):
    """Per-candidate features, computed from a prefix only."""
    rows = torch.arange(len(points), device=points.device)
    now = points[rows, current][:, None]
    target = points[rows, start][:, None]
    options = points[rows[:, None], available]
    move = options - now
    length = move.norm(dim=-1)
    origin = context.radius[rows, current][:, None]
    radius = context.radius.gather(1, available)
    incoming = now - points[rows, previous][:, None]
    back = target - now

    def cos(vector):
        return ((move * vector).sum(-1) / (length * vector.norm(dim=-1)).clamp_min(1e-12)).clamp(-1, 1)

    # Keep a separate live mask for every trajectory, including independent views.
    live = torch.zeros(points.shape[:2], device=points.device, dtype=points.dtype)
    live.scatter_(1, available, 1.)
    ids = torch.cat((current[:, None], available), dim=1)
    nearby = context.neighbors[rows[:, None], ids]
    active = live.gather(1, nearby.flatten(1)).view_as(nearby)
    small, large = active[:, :, :8].mean(-1), active.mean(-1)
    root_n = math.sqrt(points.size(1))
    return torch.stack((
        (length * root_n).log1p(), (length / origin).log1p(), (length / radius).log1p(),
        (radius / origin).log().clamp(-5, 5), (radius * root_n).log1p(),
        ((options - target).norm(dim=-1) / radius).log1p(), cos(incoming), cos(back),
        small[:, 1:], large[:, 1:], small[:, :1].expand_as(length), large[:, :1].expand_as(length),
        (length / length.amin(1, keepdim=True).clamp_min(1e-6)).log1p(),
        length.new_full(length.shape, available.size(1) / points.size(1)),
        context.log_aspect[:, None].expand_as(length), context.gain.expand_as(length)
    ), dim=-1)


class ScoreHead(nn.Module):
    """Paired heads share architecture, base features, initialization and gain."""
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown D24 head")
        self.arm = arm
        self.net = nn.Sequential(nn.Linear(128 + FEATURES, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, hidden, features):
        hidden = F.layer_norm(hidden, (128,))
        if self.arm == "hidden":
            features = hidden.new_zeros((*hidden.shape[:-1], FEATURES))
        return 2 * self.net(torch.cat((hidden, features), -1)).squeeze(-1).tanh()


class ScaleDecoder(DeepDecoder):
    """One gated Transformer and one bounded residual head for each decision."""
    def __init__(self, checkpoint, head):
        if sha256(checkpoint) != DEEP_ASSETS[BASE][2]:
            raise ValueError("D24 backbone mismatch")
        super().__init__(checkpoint, 24, 128)
        self.head = head.requires_grad_(False).eval()

    @classmethod
    def restore(cls, checkpoint, adapter):
        state = load_checkpoint(adapter)
        if state.get("format") != FORMAT or state.get("backbone_sha256") != DEEP_ASSETS[BASE][2]:
            raise ValueError("Incompatible D24 calibration checkpoint")
        head = ScoreHead(state["arm"])
        head.load_state_dict(state["head"], strict=True)
        if not all(torch.isfinite(p).all().item() for p in head.parameters()):
            raise ValueError("Nonfinite calibration weights")
        return cls(checkpoint, head)

    def prepare(self, points):
        cache = super().prepare(points)
        context = neighborhood(points)
        # Skip the head entirely when every gain in this batch is exactly zero.
        return cache, context if context.gain.any().item() else None

    def logits(self, cache, available, start, current, previous, *, fused=False):
        if fused:
            raise ValueError("D24 uses independent views")
        base, context = cache
        hidden = self.hidden(base, available, start, current)
        logits = self.backbone.decoder.Linear_final(hidden).squeeze(-1)
        if context is None:
            return logits
        features = (geometry(base.points, context, available, start, current, previous)
                    if self.head.arm == "scale" else None)
        return logits + context.gain * self.head(hidden, features)
