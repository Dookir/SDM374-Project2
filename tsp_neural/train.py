"""Supervised SIL fine-tuning, offline repair mining, and window selection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import save_arrays, ttpl_cases
from .model import WindowHead, load_checkpoint, load_policy
from .solver import NeuralSolver, normalize, path_lengths, synchronize, view


WINDOW_SIZES = (32, 64, 128)


def save_checkpoint(path, **values):
    temporary = path.with_suffix(".tmp")
    torch.save(values, temporary)
    temporary.replace(path)


def route_batch(coords, tours, rng, batch, length, repair):
    indices = rng.integers(len(coords), size=batch)
    points = coords[indices]
    permutation = tours[indices].astype(np.int64)
    if repair:
        # Mined windows store one endpoint at each end. Reversing is also valid.
        reverse = rng.random(batch) < .5
        permutation[reverse] = permutation[reverse, ::-1]
        step = int(rng.integers(1, length - 2))
        first, current = permutation[:, -1], permutation[:, step - 1]
        candidates = permutation[:, step:-1]
    else:
        count = permutation.shape[1]
        start = rng.integers(count, size=(batch, 1))
        direction = rng.choice([-1, 1], size=(batch, 1))
        order = (start + direction * np.arange(count)) % count
        permutation = np.take_along_axis(permutation, order, axis=1)
        if length is None:
            step = int(rng.integers(1, count - 1))
            first, current = permutation[:, 0], permutation[:, step - 1]
            candidates = permutation[:, step:]
        else:
            # Crop before normalizing to match inference on a fixed-endpoint window.
            points = points[np.arange(batch)[:, None], permutation[:, :length]]
            first = np.full(batch, length - 1, dtype=np.int64)
            step = int(rng.integers(1, length - 2))
            current = np.full(batch, step - 1, dtype=np.int64)
            candidates = np.broadcast_to(np.arange(step, length - 1), (batch, length - 1 - step))
    target = candidates[:, 0]
    candidates = np.sort(candidates, axis=1)
    label = (candidates == target[:, None]).argmax(axis=1)
    return normalize(view(points, int(rng.integers(8)))).astype(np.float32), first, current, candidates, label


def development_gap(model, cases, args):
    model.eval()
    solver = NeuralSolver(model, amp=args.amp)
    if not args.dev_windows:
        lengths = []
        for start in range(0, len(cases), 4):
            coords = np.stack([points for _, points, _ in cases[start:start + 4]])
            tours = solver.decode(coords)
            lengths.extend(path_lengths(coords[np.arange(len(coords))[:, None], tours], closed=True))
    else:
        lengths = [path_lengths(points[solver.solve(points, windows=args.dev_windows, seed=index)[0]],
                                closed=True) for index, (_, points, _) in enumerate(cases)]
    model.train()
    return 100 * (sum(lengths) / sum(case[2] for case in cases) - 1)


def fit(args):
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    model = load_policy(args.checkpoint, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    with np.load(args.data, allow_pickle=False) as pool:
        coords, tours = pool["coords"], pool["tours"]
    repair = {}
    if args.repair:
        with np.load(args.repair, allow_pickle=False) as data:
            repair = {size: (data[f"coords_{size}"], data[f"tours_{size}"]) for size in WINDOW_SIZES}
    cases = list(islice(ttpl_cases(args.dev), args.dev_limit))
    if not cases:
        raise ValueError("Empty development set")
    if args.batch <= 0 or args.effective_batch % args.batch:
        raise ValueError("Effective batch must be divisible by the microbatch")
    accumulation = args.effective_batch // args.batch
    best_path = args.output / "best.pt"
    latest_path = args.output / "latest.pt"
    if args.resume and latest_path.exists():
        state = load_checkpoint(latest_path)
        model.load_state_dict(state["model_state_dict"])
        opt.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        start, best, stale = state["step"], state["gap"], state["stale"]
        if stale >= args.patience:
            return
    else:
        start, stale = 0, 0
        best = development_gap(model, cases, args)
        save_checkpoint(best_path, model_state_dict=model.state_dict(), step=0, gap=float(best))
        print(f"Development gap at step 0: {best:.5f}%", flush=True)
    model.train()
    started = time.monotonic()
    loss_total = 0
    amp = args.amp and device.type == "cuda"
    for step in range(start + 1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        for micro in range(accumulation):
            if repair and micro % 2:
                size = int(rng.choice(WINDOW_SIZES))
                batch = route_batch(*repair[size], rng, args.batch, size, True)
            else:
                use_window = repair or (step + micro) % 2 == 0
                size = int(rng.choice(WINDOW_SIZES)) if use_window else None
                batch = route_batch(coords, tours, rng, args.batch, size, False)
            x, goal, current, candidates, labels = (torch.as_tensor(v, device=device) for v in batch)
            with torch.autocast(device.type, dtype=torch.bfloat16 if amp else None, enabled=amp):
                logits = model(x, goal, current, candidates)
                loss = F.cross_entropy(logits.float(), labels)
            (loss / accumulation).backward()
            loss_total += loss.detach() / accumulation
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % args.log_every == 0 or step == args.steps:
            synchronize(device)
            print(f"Step {step}/{args.steps} loss sum {loss_total.item():.3f} "
                  f"elapsed {time.monotonic() - started:.1f}s", flush=True)
            loss_total = 0
        if step % args.validate_every == 0 or step == args.steps:
            gap = float(development_gap(model, cases, args))
            print(f"Development gap at step {step}: {gap:.5f}%", flush=True)
            if gap < best:
                best, stale = gap, 0
                save_checkpoint(best_path, model_state_dict=model.state_dict(), step=step, gap=gap)
            else:
                stale += 1
            save_checkpoint(latest_path, model_state_dict=model.state_dict(), optimizer=opt.state_dict(),
                            rng=rng.bit_generator.state, step=step, gap=float(best), stale=stale)
            if stale >= args.patience:
                break


def fixed_endpoint_teacher(lkh, points, seconds, seed):
    count = len(points)
    try:
        tour = lkh.run(normalize(points), seconds, seed, initial=np.arange(count), quality=True,
                       fixed_edges=[(0, count - 1)])
    except (RuntimeError, subprocess.TimeoutExpired):
        return None
    tour = np.roll(tour, -int(np.flatnonzero(tour == 0)[0]))
    if tour[1] == count - 1:
        tour = np.r_[tour[:1], tour[:0:-1]]
    if tour[-1] != count - 1:
        raise RuntimeError("Teacher returned a route without the required endpoint edge")
    if path_lengths(points[tour]) >= path_lengths(points) - 1e-10:
        return None
    return tour


def mine(args):
    rng = np.random.default_rng(args.seed)
    solver = NeuralSolver(load_policy(args.checkpoint, args.device), amp=args.amp)
    with np.load(args.data, allow_pickle=False) as pool:
        coords = pool["coords"]
    if args.offset + args.count > len(coords):
        raise ValueError("Requested mining range exceeds the independent training split")
    coords = coords[args.offset:args.offset + args.count]
    if not args.gains:
        from neural_tsp.search import LKH

        teacher = LKH(args.lkh, args.scratch)
    examples = {size: ([], []) for size in WINDOW_SIZES}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(coords), args.batch):
            points = coords[start:start + args.batch]
            tours = solver.decode(points)
            for size in WINDOW_SIZES:
                offsets = np.arange(size) + rng.integers(1000, size=(len(points), 1))
                cities = np.take_along_axis(tours, offsets % 1000, axis=1)
                windows = points[np.arange(len(points))[:, None], cities]
                saved_points, saved_labels = examples[size]
                if args.gains:
                    order = solver.decode(windows, fixed_end=True)
                    after = windows[np.arange(len(windows))[:, None], order]
                    before = path_lengths(windows)
                    gains = np.maximum(0, before - path_lengths(after)) / before.clip(1e-12)
                    saved_points.extend(windows)
                    saved_labels.extend(gains)
                else:
                    jobs = [(window, args.seed + (start + index) * 128 + size)
                            for index, window in enumerate(windows)]
                    labels = pool.map(lambda job: fixed_endpoint_teacher(teacher, job[0], args.seconds, job[1]), jobs)
                    for window, label in zip(windows, labels):
                        if label is not None:
                            saved_points.append(window)
                            saved_labels.append(label)
            if (start // args.batch) % 8 == 0 or start + args.batch >= len(coords):
                print(f"Mined {min(start + args.batch, len(coords))}/{len(coords)} graphs", flush=True)
    arrays = {}
    for size, (points, labels) in examples.items():
        if not points:
            raise ValueError(f"No training windows of size {size}")
        arrays[f"coords_{size}"] = np.asarray(points)
        arrays[f"{'gains' if args.gains else 'tours'}_{size}"] = np.asarray(labels)
    save_arrays(args.output, **arrays)


def fit_head(args):
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    head = WindowHead().to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr)
    with np.load(args.data, allow_pickle=False) as data:
        windows = {size: (normalize(data[f"coords_{size}"]), data[f"gains_{size}"]) for size in WINDOW_SIZES}
    for step in range(1, args.steps + 1):
        size = int(rng.choice(WINDOW_SIZES))
        coords, gains = windows[size]
        selected = rng.integers(len(coords), size=args.batch)
        points = torch.as_tensor(coords[selected], device=device, dtype=torch.float32)
        targets = torch.as_tensor(gains[selected] * 100, device=device, dtype=torch.float32)
        loss = F.smooth_l1_loss(head(points), targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == args.steps:
            print(f"Head step {step}/{args.steps}: loss={loss.item():.4f}", flush=True)
    save_checkpoint(args.output, head=head.state_dict(), steps=args.steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("fit", "mine", "head"):
        sub = commands.add_parser(command)
        sub.add_argument("--data", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--device", default="cuda")
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument("--batch", type=int, default=16 if command != "head" else 64)
        if command != "head":
            sub.add_argument("--checkpoint", type=Path, required=True)
            sub.add_argument("--amp", action="store_true")
        if command != "mine":
            sub.add_argument("--lr", type=float, default=1e-5 if command == "fit" else 1e-4)
            sub.add_argument("--steps", type=int, default=6000 if command == "fit" else 2000)
        if command == "fit":
            sub.add_argument("--effective-batch", type=int, default=64)
            sub.add_argument("--dev", type=Path, required=True)
            sub.add_argument("--dev-limit", type=int, default=24)
            sub.add_argument("--dev-windows", type=int, default=0)
            sub.add_argument("--log-every", type=int, default=100)
            sub.add_argument("--validate-every", type=int, default=1000)
            sub.add_argument("--patience", type=int, default=5)
            sub.add_argument("--resume", action="store_true")
            sub.add_argument("--repair", type=Path)
        if command == "mine":
            sub.add_argument("--count", type=int, default=2000)
            sub.add_argument("--offset", type=int, default=0)
            sub.add_argument("--gains", action="store_true")
            sub.add_argument("--lkh", type=Path)
            sub.add_argument("--scratch", type=Path)
            sub.add_argument("--seconds", type=float, default=.3)
            sub.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == "fit":
        args.output.mkdir(parents=True, exist_ok=True)
        if args.repair and args.effective_batch // args.batch < 2:
            parser.error("Repair training needs at least two microbatches per update")
        fit(args)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.command == "mine":
            if not args.gains and (not args.lkh or not args.scratch):
                parser.error("Teacher mining requires --lkh and --scratch")
            mine(args)
        else:
            fit_head(args)


if __name__ == "__main__":
    main()
