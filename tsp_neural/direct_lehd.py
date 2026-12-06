"""Course LEHD next-city logits with an optional learned live-neighborhood bias."""
import importlib.util
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple, Optional

import torch
from torch import nn

from .model import load_checkpoint


class LEHDCache(NamedTuple):
    points: torch.Tensor
    neighbors: Optional[torch.Tensor]


@torch.no_grad()
def neighbor_table(points):
    """Return nearest other city IDs, breaking equal distances by input city ID."""
    if points.ndim != 3 or points.shape[2] != 2 or points.shape[1] < 2:
        raise ValueError("Expected [batch, cities, 2] coordinates with at least two cities")
    n = points.size(1)
    k = min(32, n - 1)
    chunks = []
    for part in points.split(max(1, 4_000_000 // (n * n))):
        coords = part.float()
        distances = torch.cdist(coords, coords, compute_mode="donot_use_mm_for_euclid_dist")
        distances.diagonal(dim1=1, dim2=2).fill_(float("inf"))
        ordered = torch.argsort(distances, dim=2, stable=True)
        chunks.append(ordered[:, :, :k].contiguous())
    return torch.cat(chunks, dim=0)


def _load_source(folder, name):
    path = folder / (name + ".py")
    spec = importlib.util.spec_from_file_location("ttpl_lehd_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def neighborhood_features(cache, available, current, candidates):
    points, neighbors = cache
    batch, n = points.shape[:2]
    remaining = points.new_full(candidates.shape, available.size(1) / n)
    if neighbors is None:
        features = points.new_zeros((*candidates.shape, 5))
        features[:, :, -1] = remaining
        return features
    # Occupancy counts include every unvisited city, including those outside K=100.
    live = torch.zeros((batch, n), device=points.device, dtype=torch.bool)
    live.scatter_(1, available, True)
    rows = torch.arange(batch, device=points.device)
    cities = torch.cat((current[:, None], candidates), dim=1)
    nearby = neighbors[rows[:, None], cities]
    live_neighbors = live[rows[:, None, None], nearby]
    local8 = live_neighbors[:, :, :8].to(points.dtype).mean(dim=2)
    local32 = live_neighbors.to(points.dtype).mean(dim=2)
    return torch.stack((
        local8[:, :1].expand_as(remaining), local32[:, :1].expand_as(remaining),
        local8[:, 1:], local32[:, 1:], remaining,
    ), dim=-1)


class DirectLEHD(nn.Module):
    """One differentiable LEHD decision using TTPL's projection and K=100 shortlist."""

    def __init__(self, repo, checkpoint, *, dynamic=False, unfreeze_blocks=2):
        super().__init__()
        folder = Path(repo) / "lehd" / "TSP"
        upstream = _load_source(folder, "TSPModel")
        self.project = _load_source(folder, "projection").projection_1k
        self.fuse_views = upstream.MVDF_POMO
        self.backbone = upstream.TSPModel(
            mode="test", embedding_dim=128, sqrt_embedding_dim=128 ** 0.5,
            decoder_layer_num=6, qkv_dim=16, head_num=8, ff_hidden_dim=512,
            knearest=True, k_nearest_nodes=100, coor_projection=True,
        )
        data = checkpoint if isinstance(checkpoint, Mapping) else load_checkpoint(checkpoint)
        self.backbone.load_state_dict(data.get("model_state_dict", data))
        layers = self.backbone.decoder.layers
        if not 0 <= unfreeze_blocks <= len(layers):
            raise ValueError("Invalid number of trainable LEHD decoder blocks")
        self.backbone.requires_grad_(False)
        for index in range(len(layers) - unfreeze_blocks, len(layers)):
            layers[index].requires_grad_(True)
        self.backbone.decoder.Linear_final.requires_grad_(True)
        self.dynamic = dynamic
        self.head = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def build_neighbors(self, points):
        return neighbor_table(points) if self.dynamic else None

    def prepare(self, points, neighbors=None):
        """Keep the supplied coordinate frame, including raw FP32 course inputs."""
        if self.dynamic:
            if neighbors is None:
                neighbors = self.build_neighbors(points)
            elif neighbors.shape != (*points.shape[:2], min(32, points.size(1) - 1)):
                raise ValueError("Neighbor table must correspond to the same batch of city IDs")
            neighbors = neighbors.to(device=points.device, dtype=torch.long)
        return LEHDCache(points, neighbors if self.dynamic else None)

    def logits(self, cache, available, start, current, previous, *, fused=False):
        """Return pre-softmax logits in available order; excluded candidates get -inf."""
        points = cache.points
        rows = torch.arange(points.size(0), device=points.device)
        origin = points[rows, current][:, None]
        options = points[rows[:, None], available]
        positions = None
        if available.size(1) > 100:
            distance = torch.norm(options - origin, dim=2)
            positions = torch.topk(distance, k=100, dim=1, largest=False).indices
            options = options[rows[:, None], positions]
        candidates = available if positions is None else available.gather(1, positions)
        nodes = torch.cat((points[rows, start][:, None], options, origin), dim=1)
        view_count = 1
        if available.size(1) > 1:
            nodes = self.project(nodes)
            if fused:
                nodes = self.fuse_views(nodes)
                view_count = 8
        decoder = self.backbone.decoder
        encoded = self.backbone.encoder(nodes)
        tokens = torch.cat((decoder.embedding_first_node(encoded[:, [0], :]),
                            encoded[:, 1:-1, :], decoder.embedding_last_node(encoded[:, [-1], :])), dim=1)
        for layer in decoder.layers:
            tokens = layer(tokens)
        scores = decoder.Linear_final(tokens).squeeze(-1)
        if view_count > 1:
            scores = scores.reshape(view_count, points.size(0), scores.size(1)).sum(dim=0)
        # All fused views share this prefix, so each contributes the same geometric bias.
        features = neighborhood_features(cache, available, current, candidates)
        scores = scores[:, 1:-1] + view_count * self.head(features).squeeze(-1)
        if positions is None:
            return scores
        result = scores.new_full(available.shape, float("-inf"))
        return result.scatter(1, positions, scores)
