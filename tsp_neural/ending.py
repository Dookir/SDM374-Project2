"""End-aware Hamiltonian path constructors. Every action commits one new edge."""
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .direct_decode import SQUARE, transformed
from .direct_lehd import DirectLEHD
from .model import load_checkpoint
from .train import save_checkpoint


ANCHOR = ("a1-anchor-nearest", "a1-anchor-learned")
TWO_END = ("a2-right", "a2-alternate", "a2-learned")
MILESTONES = (0, 50, 200, 500, 1500)


def _head(width):
    head = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 1))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


def _rows(points):
    return torch.arange(len(points), device=points.device)


def _remove(available, positions):
    # Preserve global ID order in case of equal score/distance.
    keep = torch.arange(available.size(1) - 1, device=available.device)[None]
    return available.gather(1, keep + (keep >= positions[:, None]))


def _ids_except(start, n):
    ids = torch.arange(n - 1, device=start.device)[None]
    return ids + (ids >= start[:, None])


class EndingModel(nn.Module):
    """Return directed committed edges in time order, including the closing edge."""

    def __init__(self, repo, checkpoint, variant, *, gate_remaining=None):
        super().__init__()
        if variant not in (*ANCHOR, *TWO_END):
            raise ValueError(f"Unknown endpoint model {variant}")
        if gate_remaining is not None and (variant != TWO_END[2] or gate_remaining < 2):
            raise ValueError("A remaining-city gate threshold requires a learned two-end model")
        self.variant = variant
        self.gate_remaining = gate_remaining
        self.lehd = DirectLEHD(repo, checkpoint, unfreeze_blocks=0)
        self.lehd.requires_grad_(False).eval()
        self.heads = nn.ModuleDict({"anchor": _head(6), "city": _head(5), "side": _head(6)})

    @property
    def device(self):
        return next(self.parameters()).device

    def load_heads(self, path):
        state = load_checkpoint(Path(path))
        if state["family"] != self.variant[:2]:
            raise ValueError("Endpoint checkpoint belongs to another family")
        self.heads.load_state_dict(state["heads"])
        return self

    def anchor_scores(self, points, origin, options, learned):
        rows = _rows(points)
        rel = points[rows[:, None], options] - points[rows, origin][:, None]
        dist = rel.norm(dim=-1)
        # Scale by the local distance to the eighth neighbor, preserving ties.
        local = dist.kthvalue(min(8, dist.size(1)), dim=1).values.clamp_min(1e-6)
        base = -(dist / local[:, None]).log1p()
        if not learned:
            return base
        center = points.mean(1) - points[rows, origin]
        features = torch.stack((base, rel[..., 0], rel[..., 1],
                                (rel - center[:, None]).norm(dim=-1),
                                (rel * center[:, None]).sum(-1) / (dist * center.norm(dim=-1)[:, None]).clamp_min(1e-6),
                                local[:, None].expand_as(base)), dim=-1)
        return base + self.heads["anchor"](features).squeeze(-1)

    def city_scores(self, cache, available, current, target):
        points = cache.points
        with torch.no_grad():
            base = self.lehd.logits(cache, available, target, current, current)
        rows = _rows(points)
        q = points[rows[:, None], available]
        end = points[rows, target][:, None]
        now = points[rows, current][:, None]
        edge, goal = q - now, end - now
        a, b, c = edge.norm(dim=-1), (q-end).norm(dim=-1), goal.norm(dim=-1)
        scale = points.size(1) ** .5
        cosine = (edge * goal).sum(-1) / (a * c).clamp_min(1e-8)
        features = torch.stack(((a * scale).log1p(), (b * scale).log1p(),
                                (c * scale).log1p().expand_as(a), cosine.clamp(-1, 1),
                                a.new_full(a.shape, available.size(1) / points.size(1))), -1)
        return base + self.heads["city"](features).squeeze(-1).tanh()

    def side_choices(self, doubled, available, left, right):
        """Two conditional predictions, made on the same remaining set."""
        options = torch.cat((available, available))
        current = torch.cat((left, right))
        target = torch.cat((right, left))
        scores = self.city_scores(doubled, options, current, target)
        pos = scores.argmax(1)
        rows = _rows(doubled.points)
        ids = options[rows, pos]
        p = scores.float().softmax(1)
        best = p.topk(min(2, p.size(1)), dim=1).values
        distance = (doubled.points[rows, current] - doubled.points[rows, ids]).norm(dim=1)
        to_target = (doubled.points[rows, target] - doubled.points[rows, ids]).norm(dim=1)
        scale = doubled.points.size(1) ** .5
        features = torch.stack((best[:, 0], best[:, 0] - best[:, -1],
                                -(p * p.clamp_min(1e-10).log()).sum(1),
                                (distance * scale).log1p(), (to_target * scale).log1p(),
                                p.new_full((len(pos),), options.size(1) / doubled.points.size(1))), dim=1)
        return (pos.reshape(2, -1).T, features.reshape(2, -1, 6).transpose(0, 1))

    def gate_logit(self, features):
        scores = self.heads["side"](features).squeeze(-1)
        return scores[:, 0] - scores[:, 1]

    def _anchor_trace(self, points):
        rows = _rows(points)
        start = current = torch.zeros_like(rows)
        available = _ids_except(start, points.size(1))
        pos = self.anchor_scores(points, start, available, self.variant == ANCHOR[1]).argmax(1)
        terminal = available[rows, pos]
        available = _remove(available, pos)
        edges = [torch.stack((terminal, start), 1)]
        cache = self.lehd.prepare(points)
        while available.size(1):
            pos = (self.city_scores(cache, available, current, terminal).argmax(1)
                   if available.size(1) > 1 else torch.zeros_like(start))
            nxt = available[rows, pos]
            edges.append(torch.stack((current, nxt), 1))
            available = _remove(available, pos)
            current = nxt
        edges.append(torch.stack((current, terminal), 1))
        return torch.stack(edges, 1)

    def _next(self, cache, doubled, available, left, right, step):
        remaining = available.size(1)
        if (self.variant == TWO_END[2] and step > 0 and remaining > 1
                and (self.gate_remaining is None or remaining <= self.gate_remaining)):
            positions, features = self.side_choices(doubled, available, left, right)
            use_left = self.gate_logit(features) > 0
            pos = torch.where(use_left, positions[:, 0], positions[:, 1])
        else:
            use_left = self.variant == TWO_END[1] and step % 2 == 1
            current, target = (left, right) if use_left else (right, left)
            pos = (self.city_scores(cache, available, current, target).argmax(1)
                   if available.size(1) > 1 else torch.zeros_like(left))
            use_left = torch.full_like(left, use_left, dtype=torch.bool)
        return self._commit(available, left, right, pos, use_left)

    @staticmethod
    def _commit(available, left, right, pos, use_left):
        nxt = available.gather(1, pos[:, None]).squeeze(1)
        edge = torch.stack((torch.where(use_left, nxt, right), torch.where(use_left, left, nxt)), 1)
        return _remove(available, pos), torch.where(use_left, nxt, left), torch.where(use_left, right, nxt), edge

    def _two_end_trace(self, points):
        cache = self.lehd.prepare(points)
        doubled = self.lehd.prepare(torch.cat((points, points))) if self.variant == TWO_END[2] else None
        left = right = torch.zeros_like(_rows(points))
        available = _ids_except(left, points.size(1))
        edges = []
        for step in range(points.size(1) - 1):
            available, left, right, edge = self._next(cache, doubled, available, left, right, step)
            edges.append(edge)
        edges.append(torch.stack((right, left), 1))
        return torch.stack(edges, 1)

    @torch.inference_mode()
    def construct(self, points):
        points = torch.as_tensor(points, dtype=torch.float32, device=self.device)
        if points.ndim != 3 or points.shape[1] < 3 or points.shape[2] != 2:
            raise ValueError("Expected a batch of at least three 2-D cities")
        trace = self._anchor_trace(points) if self.variant in ANCHOR else self._two_end_trace(points)
        return trace.cpu().numpy()


def _balanced(rng, size, uniform, count):
    if not 0 < uniform < count or size < 2 or size % 2:
        raise ValueError("Need an even balanced batch and both training distributions")
    return rng.permutation(np.r_[rng.integers(0, uniform, size // 2),
                                rng.integers(uniform, count, size // 2)])


def _augment(points, rng):
    views = rng.integers(0, 8, size=len(points))
    transformed_points = np.empty_like(points, dtype=np.float32)
    for i in np.unique(views):
        mask = views == i
        transformed_points[mask] = transformed(points[mask], SQUARE, int(i))
    return transformed_points


def _positive_mass(log_prob, positions, *more):
    # A target outside LEHD's shortlist has -inf log probability. Skip rows for
    # which all targets are unreachable, without putting infinities in backward.
    selected = log_prob.gather(1, positions[:, None])
    if more:
        selected = torch.cat((selected, *more), dim=1)
    valid = selected.isfinite().any(1)
    if not valid.any():
        return log_prob.masked_fill(~log_prob.isfinite(), 0).sum() * 0
    return -selected[valid].logsumexp(1).mean()


def teacher_loss(model, points, tours, depth):
    """A1 uses both neighbors as anchor targets; A2 accepts either extension."""
    rows = _rows(points)
    n = points.size(1)
    start = tours[:, 0]
    current = tours[:, depth-1]
    if model.variant in ANCHOR:
        options = _ids_except(start, n)
        logp = model.anchor_scores(points, start, options, True).log_softmax(1)
        first, terminal = tours[:, 1], tours[:, -1]
        one = first - (first > start).long()
        two = terminal - (terminal > start).long()
        anchor_loss = _positive_mass(logp, one, logp.gather(1, two[:, None]))
        avail = tours[:, depth:-1].sort(1).values
        scores = model.city_scores(model.lehd.prepare(points), avail, current, terminal)
        label = (avail == tours[:, depth, None]).long().argmax(1)
        return anchor_loss + _positive_mass(scores.log_softmax(1), label)
    avail = tours[:, depth:].sort(1).values
    doubled = model.lehd.prepare(torch.cat((points, points)))
    scores = model.city_scores(doubled, torch.cat((avail, avail)),
                               torch.cat((start, current)), torch.cat((current, start))).log_softmax(1)
    left, right = scores.chunk(2)
    left_label = (avail == tours[:, -1, None]).long().argmax(1)
    right_label = (avail == tours[:, depth, None]).long().argmax(1)
    # Add log 2 for the fixed equal-prior mixture, independent of the gate.
    return _positive_mass(left, left_label, right.gather(1, right_label[:, None])) + np.log(2.0)


def _supervised_step(model, train_data, uniform, batch_size, seed, step):
    points, teachers = train_data
    rng = np.random.default_rng([seed, step])
    idx = _balanced(rng, batch_size, uniform, len(points))
    n = points.shape[1]
    begin = rng.integers(0, n, (batch_size, 1))
    sign = rng.choice([-1, 1], (batch_size, 1))
    tours = np.take_along_axis(teachers[idx], (begin + sign * np.arange(n)) % n, axis=1)
    phase = (step - 1) % 3
    bands = np.array_split(np.arange(1, n - 1), 3)
    depth = int(rng.choice(bands[phase] if len(bands[phase]) else np.arange(1, n - 1)))
    inputs = torch.as_tensor(_augment(points[idx], rng), device=model.device)
    return teacher_loss(model, inputs, torch.as_tensor(tours, dtype=torch.long, device=model.device), depth)


@torch.no_grad()
def _branch_labels(model, points, remaining):
    """One shared model-generated prefix, two first moves, alternating completion."""
    size, n = points.shape[:2]
    cache = model.lehd.prepare(points)
    rows = _rows(points)
    left = right = torch.zeros_like(rows)
    available = _ids_except(left, n)
    depth = n - remaining - 1
    for step in range(depth):
        use_left = step % 2 == 1
        current, target = (left, right) if use_left else (right, left)
        pos = model.city_scores(cache, available, current, target).argmax(1)
        nxt = available[rows, pos]
        available = _remove(available, pos)
        left, right = (nxt, right) if use_left else (left, nxt)
    both = torch.cat((points, points))
    cache = model.lehd.prepare(both)
    positions, features = model.side_choices(cache, available, left, right)
    paired_positions = torch.cat((positions[:, 0], positions[:, 1]))
    available = torch.cat((available, available))
    left, right = torch.cat((left, left)), torch.cat((right, right))
    rows = _rows(both)
    nxt = available[rows, paired_positions]
    force_left = rows < size
    source = torch.where(force_left, left, right)
    # The prefix cost cancels exactly for the two competing continuations.
    cost = (both[rows, source] - both[rows, nxt]).norm(dim=1)
    left, right = torch.where(force_left, nxt, left), torch.where(force_left, right, nxt)
    available = _remove(available, paired_positions)
    for step in range(depth + 1, n - 1):
        use_left = step % 2 == 1
        current, target = (left, right) if use_left else (right, left)
        pos = (model.city_scores(cache, available, current, target).argmax(1)
               if available.size(1) > 1 else torch.zeros_like(left))
        nxt = available[rows, pos]
        cost += (both[rows, current] - both[rows, nxt]).norm(dim=1)
        left, right = (nxt, right) if use_left else (left, nxt)
        available = _remove(available, pos)
    cost += (both[rows, left] - both[rows, right]).norm(dim=1)
    costs = cost.reshape(2, size)
    return features, (costs[1] - costs[0]) / costs.mean(0).clamp_min(1e-8)


def _fit_gate(model, coords, *, states, batch_size, uniform_count, seed, deadline):
    # Use the same graph IDs, views, positions and label rule for all checkpoints.
    rng = np.random.default_rng(seed)
    samples, differences = [], []
    for offset in range(0, states, batch_size):
        if time.monotonic() >= deadline:
            raise TimeoutError("Endpoint gate training reached its time limit")
        take = min(batch_size, states - offset)
        idx = _balanced(rng, take, uniform_count, len(coords))
        points = torch.as_tensor(_augment(coords[idx], rng), device=model.device)
        count = points.size(1)
        remaining = int(rng.integers(min(32, count - 2), min(256, count - 2) + 1))
        feat, difference = _branch_labels(model, points, remaining)
        samples.append(feat)
        differences.append(difference)
    features = torch.cat(samples)
    difference = torch.cat(differences)
    active = difference.abs() > 1e-5
    if active.any():
        optimizer = torch.optim.AdamW(model.heads["side"].parameters(), lr=1e-3)
        for _ in range(64):
            optimizer.zero_grad(set_to_none=True)
            # Positive means the left-first completion was shorter.
            loss = F.binary_cross_entropy_with_logits(model.gate_logit(features[active]),
                                                      (difference[active] > 0).float())
            loss.backward()
            optimizer.step()
    return dict(gate_states=len(features), gate_distinct=int(active.sum()),
                left_wins=int((difference > 1e-5).sum()), right_wins=int((difference < -1e-5).sum()))


def train_ending(model, train_data, folder, *, steps=1500, batch_size=16, seed=3742028,
                 uniform_count=16000, gate_states=128, gate_batch=8, time_limit=None):
    """Fit heads on training graphs, resuming only fully completed milestones."""
    if steps < 0 or batch_size < 2 or batch_size % 2:
        raise ValueError("Invalid ending training schedule")
    if gate_states < 2 or gate_states % 2 or gate_batch < 2 or gate_batch % 2:
        raise ValueError("Counterfactual states and minibatches must be even")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    milestones = sorted({k for k in MILESTONES if k <= steps} | {steps})
    family = model.variant[:2]
    supervised = [p for name, p in model.heads.named_parameters() if not name.startswith("side.")]
    optimizer = torch.optim.AdamW(supervised, lr=1e-4)
    # train_data is expected to be covered by the caller's frozen data manifest.
    contract = dict(seed=seed, family=family, steps=steps, batch=batch_size, uniform=uniform_count,
                    train_size=len(train_data[0]), cities=train_data[0].shape[1],
                    gate_states=gate_states, gate_batch=gate_batch)
    paths = {step: folder / f"step-{step:06d}.pt" for step in milestones}
    complete = {step: path for step, path in paths.items() if path.is_file()}
    last = -1
    if complete:
        last = max(complete)
        state = load_checkpoint(complete[last])
        if state["contract"] != contract:
            raise ValueError(f"Incompatible checkpoint in {folder}")
        model.load_heads(complete[last])
        optimizer.load_state_dict(state["optimizer"])
    start = time.monotonic()
    deadline = float("inf") if time_limit is None else start + time_limit
    for step in range(last + 1, steps + 1):
        if time.monotonic() > deadline:
            break
        if step:
            optimizer.zero_grad(set_to_none=True)
            loss = _supervised_step(model, train_data, uniform_count, batch_size, seed, step)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(supervised, 1.0, error_if_nonfinite=True)
            optimizer.step()
        if step in paths:
            gate = {}
            if family == "a2" and step:
                try:
                    gate = _fit_gate(model, train_data[0], states=gate_states, batch_size=gate_batch,
                                     uniform_count=uniform_count, seed=seed + 1, deadline=deadline)
                except TimeoutError:
                    break
            save_checkpoint(paths[step], heads=model.heads.state_dict(), optimizer=optimizer.state_dict(), step=step,
                            family=family, contract=contract, teacher_states=step*batch_size, gate=gate)
            complete[step] = paths[step]
            print(dict(family=family, step=step, elapsed=round(time.monotonic()-start, 1),
                       teacher_states=step * batch_size, **gate), flush=True)
    return complete
