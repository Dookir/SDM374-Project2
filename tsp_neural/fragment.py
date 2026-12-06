"""Construct a TSP cycle by irrevocably joining free ends of learned path fragments."""
import math

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn
from torch.nn import functional as F

try:
    from numba import njit
except ImportError:
    njit = None


def _geometry(points):
    # Rank by float64 Euclidean distance and use city ID to break ties.
    distance = cdist(points, points)
    np.fill_diagonal(distance, np.inf)
    rank = np.argsort(distance, axis=1, kind="stable").astype(np.int32)
    np.fill_diagonal(distance, 0.)
    return distance.astype(np.float32), rank


def _initial_geometry(points):
    # cumulative path length, lower x/y, upper x/y
    geom = np.zeros((len(points), 5), dtype=np.float32)
    geom[:, 1:3] = points
    geom[:, 3:5] = points
    return geom


def _merge_geometry(geom, edge_length, i, j, a, b):
    length = geom[i, 0] + geom[j, 0] + edge_length
    geom[a, 0] = geom[b, 0] = length
    extent2 = 0.0
    for dim in range(2):
        low = min(geom[i, 1 + dim], geom[j, 1 + dim])
        high = max(geom[i, 3 + dim], geom[j, 3 + dim])
        geom[a, 1 + dim] = geom[b, 1 + dim] = low
        geom[a, 3 + dim] = geom[b, 3 + dim] = high
        extent2 += (high - low) ** 2
    return length, math.sqrt(extent2)


if njit is not None:
    _initial_geometry = njit(_initial_geometry)
    _merge_geometry = njit(_merge_geometry)


def _join(mate, size, geom, dist, i, j):
    # A singleton is its own opposite end. Internal cities are marked -1.
    a, b = mate[i], mate[j]
    new_size = size[i] + size[j]
    _merge_geometry(geom, dist[i, j], i, j, a, b)
    mate[i] = -1
    mate[j] = -1
    mate[a] = b
    mate[b] = a
    size[a] = new_size
    size[b] = new_size


def _options(mate, rank, k, components):
    free = np.flatnonzero(mate >= 0)
    if components <= 32:
        a, b = np.triu_indices(len(free), k=1)
        i, j = free[a], free[b]
        valid = mate[i] != j
        return i[valid], j[valid]
    # At most one other endpoint belongs to the same component. Widen the prefix
    # until every row has its actual k closest admissible free endpoints.
    n = len(mate)
    width = min(n, max(2 * k, math.ceil(1.25 * n * (k + 2) / len(free))))
    while True:
        nearest = rank[free, :width]
        valid = (mate[nearest] >= 0) & (nearest != free[:, None]) & (nearest != mate[free, None])
        if width == n or (valid.sum(1) >= min(k, len(free) - 1)).all():
            break
        # A path of size >1 excludes itself and its other end, not just itself.
        needed = np.minimum(k, len(free) - 1 - (mate[free] != free))
        if (valid.sum(1) >= needed).all():
            break
        width = min(width * 2, n)
    valid &= valid.cumsum(1) <= k
    row, col = np.nonzero(valid)
    i, j = free[row], nearest[row, col]
    key = np.unique(np.minimum(i, j) * n + np.maximum(i, j))
    return key // n, key % n


def _endpoint_features(points, dist, mate, size):
    n = len(mate)
    ids = np.arange(n)
    other = np.maximum(mate, 0)
    span = dist[ids, other]
    axis = (points[other] - points) / np.maximum(span[:, None], 1e-8)
    features = np.stack((np.log(size) / math.log(n), np.log1p(span * math.sqrt(n)), size == 1), axis=1)
    return features.astype(np.float32), axis.astype(np.float32)


def _pair_features(points, dist, mate, size, geom, i, j):
    features, axis = _endpoint_features(points, dist, mate, size)
    direction = (points[j] - points[i]) / np.maximum(dist[i, j, None], 1e-8)
    turn = ((axis[i] - axis[j]) * direction).sum(axis=1)
    extent = np.linalg.norm(geom[:, 3:5] - geom[:, 1:3], axis=1)
    shape = np.log1p(np.column_stack((geom[:, 0], extent)) * math.sqrt(len(mate)))
    return np.column_stack((features[i] + features[j], turn, np.abs(features[i, 0] - features[j, 0]),
                            shape[i] + shape[j])).astype(np.float32)


def _fast_trace(points, dist, rank, static, coeff, k):
    n = len(points)
    mate = np.arange(n, dtype=np.int32)
    size = np.ones(n, dtype=np.int32)
    geom = _initial_geometry(points)
    features = np.zeros((n, 4), dtype=np.float32)  # log size, bias, inward axis x/y
    features[:, 1] = coeff[2]
    trace = np.empty((n, 2), dtype=np.int32)
    logn, scale = math.log(n), math.sqrt(n)
    for step in range(n - 1):
        limit = k if n - step > 32 else n
        best, bi, bj = -np.inf, n, n
        for i in range(n):
            if mate[i] < 0:
                continue
            valid = 0
            for slot in range(n):
                j = rank[i, slot]
                if mate[j] < 0 or i == j or mate[i] == j:
                    continue
                value = static[i, j] + features[i, 1] + features[j, 1]
                alignment = ((features[i, 2] - features[j, 2]) * (points[j, 0] - points[i, 0])
                             + (features[i, 3] - features[j, 3]) * (points[j, 1] - points[i, 1]))
                value += coeff[3] * alignment / max(dist[i, j], 1e-8)
                value += coeff[4] * abs(features[i, 0] - features[j, 0])
                a, b = min(i, j), max(i, j)
                if value > best or (value == best and (a < bi or (a == bi and b < bj))):
                    best, bi, bj = value, a, b
                valid += 1
                if valid == limit:
                    break
        if bi == n:
            raise RuntimeError("No finite legal neural connection")
        trace[step, 0], trace[step, 1] = bi, bj
        a, b = mate[bi], mate[bj]
        count = size[bi] + size[bj]
        mate[bi] = mate[bj] = -1
        mate[a], mate[b] = b, a
        size[a] = size[b] = count
        length, extent = _merge_geometry(geom, dist[bi, bj], bi, bj, a, b)
        span = dist[a, b]
        log_size = math.log(count) / logn
        bias = coeff[0] * log_size + coeff[1] * math.log1p(span * scale)
        bias += coeff[5] * math.log1p(length * scale) + coeff[6] * math.log1p(extent * scale)
        features[a, 0] = features[b, 0] = log_size
        features[a, 1] = features[b, 1] = bias
        for dim in range(2):
            features[a, 2 + dim] = (points[b, dim] - points[a, dim]) / max(span, 1e-8)
            features[b, 2 + dim] = -features[a, 2 + dim]
    ends = np.nonzero(mate >= 0)[0]
    trace[-1, 0], trace[-1, 1] = ends[0], ends[1]
    return trace


_compiled_trace = njit(nogil=True)(_fast_trace) if njit is not None else None


def _numpy_trace(points, dist, rank, static, coeff, k):
    n = len(points)
    mate = np.arange(n)
    size = np.ones(n, dtype=np.int32)
    geom = _initial_geometry(points)
    trace = np.empty((n, 2), dtype=np.int32)
    for step in range(n - 1):
        i, j = _options(mate, rank, k, n - step)
        dynamic = _pair_features(points, dist, mate, size, geom, i, j)
        chosen = np.argmax(static[i, j] + (dynamic * coeff).sum(1))
        a, b = i[chosen], j[chosen]
        trace[step] = a, b
        _join(mate, size, geom, dist, a, b)
    trace[-1] = np.flatnonzero(mate >= 0)
    return trace


class FragmentModel(nn.Module):
    """Sparse geometric node encoder and symmetric static/dynamic endpoint logits."""
    def __init__(self, width=64, k=32):
        super().__init__()
        if width < 4 or k < 1:
            raise ValueError("Expected width >= 4 and positive k")
        self.k = k
        self.node = nn.Linear(2, width)
        self.messages = nn.ModuleList(nn.Sequential(nn.Linear(width + 3, width), nn.SiLU(), nn.Linear(width, width))
                                      for _ in range(2))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in self.messages)
        self.edge_key = nn.Linear(width, width // 2)
        self.edge_bias = nn.Linear(width, 1)
        self.distance_weight = nn.Parameter(torch.tensor(1.))
        self.dynamic = nn.Parameter(torch.zeros(7))
        self.last_training = {}

    def _encode(self, points, nearest):
        h = self.node(points)
        batch = torch.arange(len(points), device=points.device)[:, None, None]
        delta = (points[batch, nearest] - points[:, :, None]) * math.sqrt(points.size(1))
        edge_geometry = torch.cat((delta, delta.norm(dim=-1, keepdim=True)), -1)
        for message, norm in zip(self.messages, self.norms):
            adjacent = h[batch, nearest]
            h = norm(h + message(torch.cat((adjacent, edge_geometry), dim=-1)).mean(2))
        return self.edge_key(h), self.edge_bias(h).squeeze(-1)

    def _arrays(self, points):
        if torch.is_tensor(points):
            points = points.detach().cpu().numpy()
        points = np.asarray(points)
        if points.ndim != 3 or points.shape[-1] != 2 or not len(points) or points.shape[1] < 3 or not np.isfinite(points).all():
            raise ValueError("Expected [batch, n>=3, 2] finite coordinates")
        geometry = [_geometry(p) for p in points]
        dist, rank = zip(*geometry)
        device = self.distance_weight.device
        xy = torch.as_tensor(points, device=device, dtype=torch.float32)
        neighbors = np.stack([r[:, :min(16, len(r)-1)] for r in rank])
        return xy, np.asarray(points, dtype=np.float32), dist, rank, torch.as_tensor(neighbors, device=device, dtype=torch.long)

    @torch.inference_mode()
    def construct(self, points, *, shortest=False):
        xy, p, dist, rank, nbr = self._arrays(points)
        if shortest:
            costs = [-d for d in dist]
            coeff = np.zeros(7, dtype=np.float32)
        else:
            keys, bias = self._encode(xy, nbr)
            scores = (keys @ keys.transpose(1, 2)) / math.sqrt(keys.size(-1))
            scores = scores + (bias[:, None, :] + bias[:, :, None])
            static = scores.float().cpu().numpy()
            weight = F.softplus(self.distance_weight).item() * math.sqrt(xy.size(1))
            costs = [s - weight * d for s, d in zip(static, dist)]
            coeff = self.dynamic.detach().float().cpu().numpy()
        decode = _compiled_trace or _numpy_trace
        return np.stack([decode(coords, d, r, cost, coeff, self.k)
                         for coords, d, r, cost in zip(p, dist, rank, costs)])

    def teacher_loss(self, points, tours, *, rng, components=None):
        xy, coords, dists, ranks, nbr = self._arrays(points)
        keys, bias = self._encode(xy, nbr)
        if torch.is_tensor(tours):
            tours = tours.detach().cpu().numpy()
        tours = np.asarray(tours)
        if tours.shape != xy.shape[:2] or not np.all(np.sort(tours, axis=1) == np.arange(xy.size(1))):
            raise ValueError("Teacher tours must be zero-based permutations")
        n = xy.size(1)
        count = (rng.integers(2, n + 1, size=len(xy)) if components is None
                 else np.broadcast_to(components, (len(xy),)))
        if np.any((count < 2) | (count > n)):
            raise ValueError("Training forests need 2..N components")
        losses, skipped = [], 0
        for sample, (tour, p, dist, rank, parts) in enumerate(zip(tours, coords, dists, ranks, count)):
            # Delete a uniformly random subset of teacher edges; retain immutable undirected chains.
            mate = np.arange(n)
            size = np.ones(n, dtype=np.int32)
            geom = _initial_geometry(p)
            teacher_neighbor = np.roll(tour, -1)
            for edge in rng.choice(n, size=n - int(parts), replace=False):
                _join(mate, size, geom, dist, tour[edge], teacher_neighbor[edge])
            i, j = _options(mate, rank, self.k, parts)
            tour_pos = np.empty(n, dtype=np.int32)
            tour_pos[tour] = np.arange(n)
            difference = np.abs(tour_pos[i] - tour_pos[j]); positive = (difference == 1) | (difference == n - 1)
            if not np.any(positive):
                skipped += 1
                continue
            features = torch.as_tensor(_pair_features(p, dist, mate, size, geom, i, j), device=xy.device)
            d = torch.as_tensor(dist[i, j], device=xy.device)
            i = torch.as_tensor(i, dtype=torch.long, device=xy.device)
            j = torch.as_tensor(j, dtype=torch.long, device=xy.device)
            scores = (keys[sample, i] * keys[sample, j]).sum(-1) / math.sqrt(keys.size(-1))
            scores = scores + bias[sample, i] + bias[sample, j] - F.softplus(self.distance_weight) * math.sqrt(n) * d
            scores = scores + features @ self.dynamic
            correct = torch.as_tensor(positive, device=xy.device)
            losses.append(scores.logsumexp(0) - scores[correct].logsumexp(0))
        self.last_training = dict(graphs=len(xy), no_positive=skipped)
        return torch.stack(losses).mean() if losses else (keys.sum() + bias.sum() + self.dynamic.sum()) * 0


def train_fragment(model, coords, tours, *, steps, seed=3742028, batch=4, learning_rate=1e-4, callback=None):
    """Train on balanced thousand-city graphs and rotate early/middle/late states."""
    if batch < 2 or batch % 2 or steps < 1 or len(coords) <= 16000 or len(tours) != len(coords):
        raise ValueError("Expected the matched 16k uniform + shifted pool and even batch")
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    phases = np.array_split(np.arange(2, coords.shape[1] + 1), 3)
    model.train()
    for step in range(1, steps + 1):
        indices = rng.permutation(np.r_[rng.integers(0, 16000, batch // 2),
                                        rng.integers(16000, len(coords), batch // 2)])
        components = [rng.choice(phases[((step - 1) * batch + i) % 3]) for i in range(batch)]
        optimizer.zero_grad(set_to_none=True)
        loss = model.teacher_loss(coords[indices], tours[indices], rng=rng, components=components)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if callback is not None:
            callback(step, dict(loss=loss.item(), **model.last_training))
    return model
