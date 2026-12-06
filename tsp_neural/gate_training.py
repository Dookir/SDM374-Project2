"""Train a two-end choice head from paired completions of its own prefixes."""
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .construction_data import sha256
from .ending import TWO_END, _augment, _ids_except, _rows
from .model import load_checkpoint
from .train import save_checkpoint


REMAINING_PHASES = ((2, 31), (32, 256), (257, 600), (601, 998))
TIE_TOLERANCE = 1e-5
UPDATE_STEPS = 64


def _edge_lengths(points, rows, edges):
    return (points[rows, edges[:, 0]] - points[rows, edges[:, 1]]).norm(dim=1)


@torch.no_grad()
def _paired_completions(model, points, original, remaining):
    """Use the frozen gate for one common prefix and both counterfactual tails."""
    size, cities = points.shape[:2]
    if not 2 <= remaining <= cities - 2:
        raise ValueError("A paired state needs two unvisited cities and a committed prefix edge")

    rows = _rows(points)
    left = right = torch.zeros_like(rows)
    available = _ids_except(left, cities)
    depth = cities - remaining - 1
    cache = model.lehd.prepare(points)
    doubled = model.lehd.prepare(torch.cat((points, points)))
    prefix = original.new_zeros(size)
    for step in range(depth):
        available, left, right, edges = model._next(cache, doubled, available, left, right, step)
        prefix += _edge_lengths(original, rows, edges)

    positions, features = model.side_choices(doubled, available, left, right)
    available = torch.cat((available, available))
    left, right = torch.cat((left, left)), torch.cat((right, right))
    first = torch.cat((positions[:, 0], positions[:, 1]))
    rows = _rows(doubled.points)
    available, left, right, edges = model._commit(available, left, right, first, rows < size)
    original = torch.cat((original, original))
    lengths = prefix.repeat(2) + _edge_lengths(original, rows, edges)
    # Both branches now execute exactly the same policy, including forced closure.
    quadrupled = model.lehd.prepare(torch.cat((doubled.points, doubled.points)))
    for step in range(depth + 1, cities - 1):
        available, left, right, edges = model._next(doubled, quadrupled, available, left, right, step)
        lengths += _edge_lengths(original, rows, edges)
    lengths += _edge_lengths(original, rows, torch.stack((right, left), dim=1))
    return features, lengths.reshape(2, size).T


def _state_batches(count, uniform, states_per_phase, batch_size, seed):
    """Use distinct training graphs and a seeded spread of depths within each phase."""
    if states_per_phase < 2 or batch_size < 2 or states_per_phase % 2 or batch_size % 2:
        raise ValueError("Each phase and batch needs equal numbers of uniform and nonuniform graphs")
    rng = np.random.default_rng(seed)
    needed = len(REMAINING_PHASES) * states_per_phase // 2
    uniform_ids = rng.choice(uniform, needed, replace=False)
    shifted_ids = uniform + rng.choice(count - uniform, needed, replace=False)
    chunks = (states_per_phase + batch_size - 1) // batch_size
    start = 0
    for low, high in REMAINING_PHASES:
        span = high - low + 1
        for chunk, offset in enumerate(range(0, states_per_phase, batch_size)):
            take = min(batch_size, states_per_phase - offset) // 2
            ids = rng.permutation(np.r_[uniform_ids[start:start + take], shifted_ids[start:start + take]])
            start += take
            lower = low + chunk * span // chunks
            upper = low + (chunk + 1) * span // chunks
            remaining = int(rng.integers(lower, max(lower + 1, upper)))
            yield (low, high), remaining, ids, rng


def _learn_side(model, features, lengths):
    difference = (lengths[:, 1] - lengths[:, 0]) / lengths.mean(1).clamp_min(1e-12)
    active = difference.abs() > TIE_TOLERANCE
    if not active.any():
        raise ValueError("Paired training produced only tied route lengths")
    # Weight a mistake by the relative extra length of taking the worse branch.
    regret = difference[active].abs().float()
    target = (difference[active] > 0).float()
    feats = features[active]
    optimizer = torch.optim.AdamW(model.heads["side"].parameters(), lr=1e-3)
    for _ in range(UPDATE_STEPS):
        optimizer.zero_grad(set_to_none=True)
        logit = model.gate_logit(feats)
        loss = (F.binary_cross_entropy_with_logits(logit, target, reduction="none") * regret).sum() / regret.sum()
        loss.backward()
        optimizer.step()
    return difference


def train_gate(model, coords, output, *, source_checkpoint, data_digest, states_per_phase=128,
               batch_size=16, uniform_count=16000, seed=3742029):
    """Write an A2 checkpoint with a new gate and the exact frozen city head."""
    if model.variant != TWO_END[2] or model.gate_remaining is not None:
        raise ValueError("Train against the full learned endpoint policy")
    if coords.ndim != 3 or coords.shape[2] != 2 or coords.shape[1] < REMAINING_PHASES[-1][1] + 2:
        raise ValueError("Training coordinates must support all four remaining-city phases")
    output = Path(output)
    source_checkpoint = Path(source_checkpoint)
    source = load_checkpoint(source_checkpoint)
    contract = dict(seed=seed, source_sha256=sha256(source_checkpoint), data_sha256=data_digest,
                    states_per_phase=states_per_phase, batch_size=batch_size, uniform_count=uniform_count,
                    phases=REMAINING_PHASES, updates=UPDATE_STEPS, tie_tolerance=TIE_TOLERANCE,
                    label_policy="frozen-learned-prefix-and-completion")
    if output.exists():
        if load_checkpoint(output).get("contract") != contract:
            raise ValueError(f"Existing gate checkpoint uses a different training setup: {output}")
        model.load_heads(output)
        return output
    model.load_heads(source_checkpoint).requires_grad_(False).eval()

    label_dir = output.parent / (output.stem + "-labels")
    label_dir.mkdir(parents=True, exist_ok=True)
    all_features, all_lengths, all_phases = [], [], []
    started = time.monotonic()
    batches = _state_batches(len(coords), uniform_count, states_per_phase, batch_size, seed)
    for i, (phase, remaining, ids, rng) in enumerate(batches):
        # Advance augmentation RNG even when reusing a completed batch.
        raw = coords[ids]
        framed = _augment(raw, rng)
        path = label_dir / f"batch-{i:03d}.pt"
        config = dict(contract=contract, phase=phase, remaining=remaining, ids=ids.tolist())
        if path.exists():
            batch = load_checkpoint(path)
            if batch["config"] != config:
                raise ValueError(f"Existing paired labels use a different setup: {path}")
            features, lengths = batch["features"], batch["closed_lengths"]
        else:
            original = torch.as_tensor(raw, dtype=torch.float64, device=model.device)
            points = torch.as_tensor(framed, device=model.device)
            features, lengths = _paired_completions(model, points, original, remaining)
            features, lengths = features.cpu(), lengths.cpu()
            save_checkpoint(path, config=config, features=features, closed_lengths=lengths)
        all_features.append(features)
        all_lengths.append(lengths)
        all_phases.extend([phase[0]] * len(ids))
        print(dict(stage="paired_gate_labels", batch=i + 1, remaining=remaining, samples=len(all_phases),
                   seconds=round(time.monotonic() - started, 1)), flush=True)

    model.heads["side"].requires_grad_(True)
    difference = _learn_side(model, torch.cat(all_features).to(model.device), torch.cat(all_lengths).to(model.device))
    phases = torch.tensor(all_phases, device=model.device)
    stats = {}
    for low, high in REMAINING_PHASES:
        diff = difference[phases == low]
        stats[f"{low}-{high}"] = dict(samples=len(diff), ties=int((diff.abs() <= TIE_TOLERANCE).sum()),
                                      left_wins=int((diff > TIE_TOLERANCE).sum()),
                                      right_wins=int((diff < -TIE_TOLERANCE).sum()))
    save_checkpoint(output, family="a2", heads=model.heads.state_dict(), step=source["step"],
                    teacher_states=source["teacher_states"], contract=contract, gate=stats)
    print(dict(stage="trained_gate", stats=stats, seconds=round(time.monotonic() - started, 1)), flush=True)
    return output
