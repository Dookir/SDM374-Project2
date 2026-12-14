"""Matched teacher-prefix experiments on a frozen D24-W128 backbone."""
import copy
import time

import numpy as np
import torch
from torch.nn import functional as F

from .checkpoints import sha256, load_checkpoint
from .data import write_json
from .deep_decoder import DEEP_ASSETS, DeepDecoder
from .scale_decoder import ARMS, BASE, FORMAT, ScoreHead, geometry, neighborhood
from .tour_geometry import normalize, view


def save_checkpoint(path, **values):
    temporary = path.with_suffix(".tmp")
    torch.save(values, temporary)
    temporary.replace(path)


def load_examples(training, seed):
    """Only a user-specified training NPZ or synthetic circles for the smoke run."""
    if training is None:
        angles = np.random.default_rng(seed).uniform(0, 2 * np.pi, size=(8, 12))
        # Half the circles include a dense arc to exercise the learned correction.
        angles[::2, :10] *= .02
        angles[::2, -2:] = [np.pi, 1.5 * np.pi]
        points = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        return points, np.argsort(angles, axis=1).astype(np.int64)
    with np.load(training, allow_pickle=False) as data:
        points, tours = data["points"], data["tours"]
    if (tours.ndim != 2 or tours.shape[0] < 1 or tours.shape[1] < 5
            or points.shape != (*tours.shape, 2)):
        raise ValueError("Expected points [B,N,2] and tours [B,N] with B >= 1 and N >= 5")
    if tours.dtype.kind not in "iu" or not np.array_equal(
            np.sort(tours, axis=1), np.broadcast_to(np.arange(tours.shape[1]), tours.shape)):
        raise ValueError("Teacher tours must be zero-based integer permutations without repeated start")
    if points.dtype.kind not in "fiu" or not np.isfinite(points).all():
        raise ValueError("Points must contain finite real coordinates")
    if points.dtype.kind in "iu":
        points = points.astype(np.float64)
    return points, tours.astype(np.int64, copy=False)


def prefix_batch(points, tours, indices, rng, phase):
    """Balanced depths, new start and direction, independent D4 view per graph."""
    n, b = tours.shape[1], len(indices)
    depths = np.array_split(np.arange(1, n-1), 3)[phase]
    depth = int(rng.choice(depths))
    offsets = rng.integers(n, size=(b, 1))
    directions = rng.choice([-1, 1], size=(b, 1))
    order = (offsets + directions * np.arange(n)) % n
    route = np.take_along_axis(tours[indices], order, axis=1)
    coords = points[indices].copy()
    frames = rng.integers(8, size=b)
    for k in np.unique(frames):
        mask = frames == k
        coords[mask] = normalize(view(coords[mask], k))
    available = np.sort(route[:, depth:], axis=1)
    label = (available == route[:, depth, None]).argmax(axis=1)
    return (coords.astype(np.float32), available, route[:, 0], route[:, depth-1],
            route[:, max(0, depth-2)], label)


def head_loss(base, delta, gain, labels):
    # The ungated auxiliary objective lets unit-square examples teach the head
    # even where the deployed residual is disabled. The KL anchors raw scores.
    raw = base + delta
    output = base + gain * delta
    distill = F.kl_div(raw.log_softmax(1), base.softmax(1), reduction="batchmean")
    loss = .65 * F.cross_entropy(output, labels) + .35 * F.cross_entropy(raw, labels) + .25 * distill
    return loss, output


def training_step(model, heads, optimizers, batch):
    points, available, start, current, previous, label = (
        torch.as_tensor(v, device=model.device) for v in batch)
    with torch.no_grad():
        cache = model.prepare(points)
        hidden = model.hidden(cache, available, start, current)
        base = model.backbone.decoder.Linear_final(hidden).squeeze(-1)
        context = neighborhood(points)
        features = geometry(points, context, available, start, current, previous)
    metrics = [F.cross_entropy(base, label), (base.argmax(1) == label).float().mean()]
    for name in ARMS:
        head, opt = heads[name], optimizers[name]
        opt.zero_grad(set_to_none=True)
        delta = head(hidden, features)
        loss, output = head_loss(base, delta, context.gain, label)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            metrics.extend([F.cross_entropy(output, label), (output.argmax(1) == label).float().mean()])
    return torch.stack(metrics).detach()


def train(output, checkpoint, steps, batch, seed, device, notify, *, training, resume=False):
    digest = sha256(checkpoint)
    if digest != DEEP_ASSETS[BASE][2]:
        raise ValueError("Unexpected base checkpoint")
    if steps < 1 or batch < 1 or seed < 0:
        raise ValueError("Use positive steps and batch size, and a nonnegative seed")
    folder = (output / "weights").resolve()
    if folder == checkpoint.parent.resolve() or checkpoint.parent.resolve() in folder.parents:
        raise ValueError("Choose an output directory outside the bundled weights")
    state_path = folder / "resume.pt"
    if resume and not state_path.is_file():
        raise ValueError("No resume checkpoint found for this output")
    if not resume and folder.exists() and any(folder.iterdir()):
        raise ValueError("Output weights exist. Choose a fresh --output or use --resume")
    points, tours = load_examples(training, seed)
    config = dict(batch=batch, seed=seed, backbone_sha256=digest,
                  training_sha256=sha256(training) if training is not None else "smoke-circles-v1")
    folder.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    model = DeepDecoder(checkpoint, 24, 128).to(device)
    control = ScoreHead("hidden").to(device)
    scale = copy.deepcopy(control)
    scale.arm = "scale"
    heads = {"hidden": control, "scale": scale}
    opts = {k: torch.optim.AdamW(h.parameters(), lr=.001, weight_decay=.01) for k,h in heads.items()}
    # Precompute the exact common graph order. Prefix and view sampling use a
    # separate RNG to keep resumed runs identical to uninterrupted runs.
    order = np.random.default_rng(seed)
    epochs = (steps * batch + len(points) - 1) // len(points)
    schedule = np.concatenate([order.permutation(len(points)) for _ in range(epochs)])[:steps*batch]
    rng = np.random.default_rng(seed + 1)
    start = 0
    if resume:
        saved = load_checkpoint(state_path)
        if saved["config"] != config or saved["step"] > steps:
            raise ValueError("Resume needs matching data, seed and batch, and no reduction in completed steps")
        start = saved["step"]
        rng.bit_generator.state = saved["rng"]
        for name in ARMS:
            heads[name].load_state_dict(saved["heads"][name])
            opts[name].load_state_dict(saved["optimizers"][name])

    def save(step):
        for name in ARMS:
            save_checkpoint(folder / f"{name}-{step:04d}.pt", format=FORMAT, arm=name, step=step,
                            backbone_sha256=digest, head=heads[name].state_dict())
        save_checkpoint(state_path, step=step, config=config, rng=rng.bit_generator.state,
                        heads={k: h.state_dict() for k,h in heads.items()},
                        optimizers={k: o.state_dict() for k,o in opts.items()})

    if start == 0:
        save(0)
    notify("training", step=start, steps=steps, states_per_step=batch)
    for step in range(start+1, steps+1):
        if step == start+1:
            began = time.monotonic()
            metrics = []
        indices = schedule[(step-1)*batch:step*batch]
        examples = prefix_batch(points, tours, indices, rng, (step-1)%3)
        metrics.append(training_step(model, heads, opts, examples))
        if step % 50 == 0 or step == steps:
            values = torch.stack(metrics).mean(0).tolist()
            record = dict(step=step, states=step*batch, window_updates=len(metrics),
                          seconds=time.monotonic()-began)
            for i, name in enumerate(("base", *ARMS)):
                record[name] = dict(teacher_ce=values[2*i], teacher_accuracy=values[2*i+1])
            write_json(folder / f"metrics-{step:04d}.json", record)
            if step in (50, 200, 500, steps) or step % 300 == 0:
                save(step)
            notify("training", steps=steps, **record)
            metrics = []
            began = time.monotonic()
    return {k: folder / f"{k}-{steps:04d}.pt" for k in ARMS}
