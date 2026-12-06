"""SIL construction policy and a closed-tour training objective."""
import math

import torch
from torch import nn

from .model import SIL, load_policy


class DirectSIL(nn.Module):
    """Adapt the last SIL decoder block and output projection on full tours."""

    def __init__(self, checkpoint_or_model):
        super().__init__()
        self.policy = (checkpoint_or_model if isinstance(checkpoint_or_model, SIL)
                       else load_policy(checkpoint_or_model, torch.device("cpu")))
        self.policy.requires_grad_(False)
        self.policy.decoder.layers[-1].requires_grad_(True)
        self.policy.decoder.Linear_final.requires_grad_(True)

    def prepare(self, points):
        return self.policy.encode(points)

    def logits(self, cache, available, start, current, previous, *, fused=False):
        if fused:
            raise ValueError("SIL constructs its views independently")
        batch = torch.arange(len(cache), device=cache.device)
        return self.policy.decoder(cache[batch, start], cache[batch, current],
                                   cache[batch[:, None], available])


@torch.no_grad()
def _sample_tours(model, points, samples, temperature, generator):
    """Sample from the same legal-action distribution that replay will score."""
    graphs, nodes = points.shape[:2]
    size = graphs * samples
    device = points.device
    cache = model.prepare(points).repeat_interleave(samples, dim=0)
    batch = torch.arange(size, device=device)
    start = torch.zeros(size, dtype=torch.long, device=device)
    previous = current = start
    available = torch.arange(1, nodes, device=device).expand(size, -1)
    tour = torch.empty(size, nodes, dtype=torch.long, device=device)
    tour[:, 0] = start
    for depth in range(1, nodes - 1):
        scores = model.logits(cache, available, start, current, previous).float() / temperature
        position = torch.multinomial(scores.softmax(-1), 1, generator=generator)
        previous, current = current, available[batch, position[:, 0]]
        tour[:, depth] = current
        keep = torch.arange(available.shape[1] - 1, device=device)[None, :]
        available = available.gather(1, keep + (keep >= position))
    tour[:, -1] = available[:, 0]
    return tour.reshape(graphs, samples, nodes)


def sil_policy_loss(model, points, *, raw_points=None, teacher_lengths=None, samples=4,
                    replay_steps=32, temperature=1.0, generator=None):
    """Estimate the policy gradient of relative tour length, averaged per decision.

    ``points`` are normalized model inputs of shape [graphs, cities, 2]. Lengths
    use ``raw_points`` when supplied. Optional teacher lengths use the same units.
    Each trajectory's baseline is computed only from the other samples of its graph.
    Replaying a uniform subset of stochastic decisions avoids retaining the full
    rollout for backpropagation. There are no optimizer steps between sampling
    and replay. The optional torch generator must be on the same device as points.
    """
    if points.ndim != 3 or points.shape[-1] != 2 or len(points) < 1 or points.shape[1] < 3:
        raise ValueError("Expected a nonempty batch of graphs with at least three cities")
    if samples < 2 or replay_steps < 1 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Need at least two rollouts, one replay decision and positive temperature")
    if raw_points is None:
        raw_points = points
    elif raw_points.shape != points.shape:
        raise ValueError("Scoring coordinates must match the shape of the normalized coordinates")

    device = points.device
    graphs, nodes = points.shape[:2]
    tours = _sample_tours(model, points, samples, temperature, generator)
    # A surrounding mixed-precision region may cache detached weights during the rollout.
    torch.clear_autocast_cache()
    with torch.no_grad():
        source = torch.arange(graphs, device=device)[:, None, None]
        ordered = raw_points.to(device=device)[source, tours]
        lengths = torch.linalg.vector_norm(ordered.roll(-1, dims=2) - ordered, dim=-1).sum(-1)
        baselines = (lengths.sum(1, keepdim=True) - lengths) / (samples - 1)
        scale = baselines
        if teacher_lengths is not None:
            scale = torch.as_tensor(teacher_lengths, dtype=lengths.dtype, device=device).reshape(-1, 1)
            if len(scale) != graphs or not torch.isfinite(scale).all() or (scale <= 0).any():
                raise ValueError("Expected one positive finite teacher length per graph")
        advantages = ((lengths - baselines) / scale.clamp_min(1e-12)).float().reshape(-1)

    routes = tours.reshape(graphs * samples, nodes)
    cache = model.prepare(points).repeat_interleave(samples, dim=0)
    replay_count = min(replay_steps, nodes - 2)
    depths = (torch.randperm(nodes - 2, device=device, generator=generator)[:replay_count] + 1).tolist()
    losses = []
    for depth in depths:
        # The suffix is exactly the unvisited set. Sorting restores the candidate
        # ordering used when sampling and argmin gives the inverse position of its first city.
        available, permutation = routes[:, depth:].sort(dim=1)
        position = permutation.argmin(dim=1, keepdim=True)
        scores = model.logits(cache, available, routes[:, 0], routes[:, depth - 1],
                              routes[:, max(0, depth - 2)]).float() / temperature
        log_prob = scores.log_softmax(-1).gather(1, position)[:, 0]
        losses.append((advantages * log_prob).mean())
    loss = torch.stack(losses).mean()
    return loss, {"mean_length": lengths.mean().item(), "mean_abs_advantage": advantages.abs().mean().item(),
                  "sampled_tours": graphs * samples, "decisions_per_tour": replay_count}
