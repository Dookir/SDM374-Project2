"""Train the geometry head on full-tour decisions and select on locked dev sets."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .construction import ConstructionSolver
from .construction_data import FAMILIES, SEED, load_training, sha256
from .data import instance_id, ttpl_cases, write_json
from .evaluate import read_baseline, summarize
from .geometry import GeometryHead, local_scales
from .model import load_checkpoint, load_policy
from .solver import normalize, path_lengths, view
from .train import save_checkpoint


def prefix_batch(coords, scales, tours, rng, size, phase, num_uniform=16000):
    uniform = rng.integers(0, num_uniform, size=size // 2)
    shifted = rng.integers(num_uniform, len(coords), size=size // 2)
    indices = rng.permutation(np.r_[uniform, shifted])
    count = tours.shape[1]
    possible = np.array_split(np.arange(1, count - 1), 3)[phase]
    depth = int(rng.choice(possible))
    offsets = rng.integers(0, count, size=(size, 1))
    directions = rng.choice([-1, 1], size=(size, 1))
    order = (offsets + directions * np.arange(count)) % count
    route = np.take_along_axis(tours[indices], order, axis=1).astype(np.int64)
    points = coords[indices].copy()
    views = rng.integers(0, 8, size=size)
    for index in range(8):
        mask = views == index
        points[mask] = normalize(view(points[mask], index))
    start, previous, current = route[:, 0], route[:, max(0, depth - 2)], route[:, depth - 1]
    candidates = np.sort(route[:, depth:], axis=1)
    label = (candidates == route[:, depth, None]).argmax(axis=1)
    return points.astype(np.float32, copy=False), scales[indices], start, previous, current, candidates, label


def next_city_loss(model, geometry, batch, device, amp):
    points, scales, start, previous, current, candidates, label = (
        torch.as_tensor(value, device=device) for value in batch
    )
    with torch.no_grad(), torch.autocast(device.type, enabled=amp, dtype=torch.bfloat16 if amp else None):
        scores = model(points, start, current, candidates)
    residual = geometry(points, scales, start, previous, current, candidates)
    return F.cross_entropy(scores.float() + residual, label)


def dev_inputs(args):
    groups = {}
    for name in ("uniform", "invit"):
        cases = list(ttpl_cases(args.splits / f"dev-{name}.txt"))
        baseline = read_baseline(args.dev / "lehd" / name / "routes.jsonl")
        official = json.loads((args.dev / "official" / name / "summary.json").read_text())
        if len(cases) != 64 or set(baseline) != {instance_id(points) for _, points, _ in cases}:
            raise ValueError(f"The {name} development baseline differs from the locked split")
        groups[name] = (cases, baseline, official)
    return groups


def evaluate_dev(solver, groups, batch_size):
    metrics = {}
    for name, (cases, baseline, _) in groups.items():
        rows = []
        for offset in range(0, len(cases), batch_size):
            batch = cases[offset:offset + batch_size]
            predictions = solver.solve_many(np.stack([points for _, points, _ in batch]))
            for (_, points, reference), (_, info) in zip(batch, predictions):
                rows.append(dict(info, id=instance_id(points), reference=reference,
                                 length=info["initial_length"]))
        metrics[name] = summarize(rows, baseline=baseline)
    return metrics


def steps_in(path):
    return sorted(path.glob("step-*.pt"))


def fit(args):
    if (args.steps < 1 or args.eval_every < 1 or args.batch < 2 or args.batch % 2
            or 64 % args.batch or args.dev_batch < 1):
        raise ValueError("Effective batch 64 requires an even, positive microbatch that divides 64")
    device = torch.device(args.device)
    amp = args.amp and device.type == "cuda"
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = load_policy(args.checkpoint, device)
    geometry = GeometryHead().to(device)
    optimizer = torch.optim.AdamW(geometry.parameters(), lr=1e-4)
    groups = dev_inputs(args)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {"sil_sha256": sha256(args.checkpoint), "training_sha256": sha256(args.data),
              "splits_sha256": sha256(args.splits / "splits.json"), "steps": args.steps,
              "eval_every": args.eval_every, "microbatch": args.batch, "dev_batch": args.dev_batch,
              "decode_nodes": args.decode_nodes, "seed": SEED, "amp": amp}
    for name in groups:
        config[f"lehd_{name}_sha256"] = sha256(args.dev / "lehd" / name / "routes.jsonl")
        config[f"official_{name}_sha256"] = sha256(args.dev / "official" / name / "routes.jsonl")
    run = args.output / "training.json"
    if run.exists() and json.loads(run.read_text()) != config:
        raise ValueError("The existing training checkpoints have different inputs or settings")
    write_json(run, config)
    checkpoints = steps_in(args.output)
    if checkpoints:
        state = load_checkpoint(checkpoints[-1])
        geometry.load_state_dict(state["geometry"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        last = state["step"]
        if last >= args.steps:
            return
    else:
        last = 0
        initial = {name: official for name, (_, _, official) in groups.items()}
        save_checkpoint(args.output / "step-0000.pt", geometry=geometry.state_dict(),
                        optimizer=optimizer.state_dict(), step=last, rng=rng.bit_generator.state,
                        sil_sha256=config["sil_sha256"], validation=initial)
        print("Step 0 uses the identical zero-initialized residual and frozen SIL dev results", flush=True)

    raw, tours = load_training(args.data)
    coords = normalize(raw)
    del raw
    scales = local_scales(coords).astype(np.float32)
    solver = ConstructionSolver(model, geometry, amp=amp, decode_nodes=args.decode_nodes)
    accumulation = 64 // args.batch
    total_loss = 0.0
    for step in range(last + 1, args.steps + 1):
        geometry.train()
        optimizer.zero_grad(set_to_none=True)
        for micro in range(accumulation):
            phase = ((step - 1) * accumulation + micro) % 3
            batch = prefix_batch(coords, scales, tours, rng, args.batch, phase)
            loss = next_city_loss(model, geometry, batch, device, amp) / accumulation
            loss.backward()
            total_loss += loss.detach()
        torch.nn.utils.clip_grad_norm_(geometry.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 100 == 0:
            print(f"Step {step}/{args.steps} mean loss {total_loss.item() / min(100, step - last):.6f}", flush=True)
            total_loss = 0.0
        if step % args.eval_every == 0 or step == args.steps:
            geometry.eval()
            metrics = evaluate_dev(solver, groups, args.dev_batch)
            save_checkpoint(args.output / f"step-{step:04d}.pt", geometry=geometry.state_dict(),
                            optimizer=optimizer.state_dict(), step=step, rng=rng.bit_generator.state,
                            sil_sha256=config["sil_sha256"], validation=metrics)
            print(json.dumps({"step": step, "validation": metrics}), flush=True)
    if any(param.grad is not None for param in model.parameters()):
        raise AssertionError("A frozen SIL weight received a gradient")


def select(args):
    candidates = []
    runs = ("original-labels", "revised-labels")
    baseline = load_checkpoint(args.training / runs[0] / "step-0000.pt")["validation"]
    comparison_settings = None
    for name in runs:
        folder = args.training / name
        config = json.loads((folder / "training.json").read_text())
        shared = {key: value for key, value in config.items() if key != "training_sha256"}
        if comparison_settings is not None and shared != comparison_settings:
            raise ValueError("Both ablations must use the same model, splits, sampling, and training budget")
        comparison_settings = shared
        paths = steps_in(folder)
        expected = list(range(0, config["steps"], config["eval_every"])) + [config["steps"]]
        states = [load_checkpoint(path) for path in paths]
        if [state["step"] for state in states] != expected:
            raise ValueError(f"Training run is incomplete: {name}")
        if states[0]["validation"] != baseline:
            raise ValueError("The two runs did not use identical frozen SIL development scores")
        for path, state in zip(paths[1:], states[1:]):
            metrics = state["validation"]
            eligible = (metrics["uniform"]["wins"] >= baseline["uniform"]["wins"]
                        and metrics["invit"]["wins"] > baseline["invit"]["wins"]
                        and metrics["invit"]["avg_aug_gap"] < baseline["invit"]["avg_aug_gap"])
            mean_gap = (metrics["uniform"]["avg_aug_gap"] + metrics["invit"]["avg_aug_gap"]) / 2
            candidates.append({"variant": name, "step": state["step"], "checkpoint": str(path.resolve()),
                               "eligible": eligible, "validation": metrics, "mean_gap": mean_gap})
    qualified = [candidate for candidate in candidates if candidate["eligible"]]
    if qualified:
        selected = min(qualified, key=lambda row: (row["mean_gap"], row["step"], row["variant"]))
    else:
        selected = {"variant": "official", "step": 0, "checkpoint": None, "validation": baseline}
    write_json(args.output, {"selected": selected, "official": baseline, "candidates": candidates})
    print(json.dumps(selected), flush=True)


def paired(a, b):
    ids = a.keys()
    if ids != b.keys():
        raise ValueError("The evaluation cases differ between models")
    d = np.asarray([a[key]["length"] - b[key]["length"] for key in ids])
    wins = int((d < -1e-8).sum())
    ties = int((abs(d) <= 1e-8).sum())
    return {"wins": wins, "ties": ties, "losses": len(a) - wins - ties, "win_rate": wins / len(a)}


def verify_views(rows, folder):
    config = json.loads((folder / "config.json").read_text())
    integer = config["integer"] == "True"
    csv = config["csv"] == "True"
    cases = list(ttpl_cases(config["dataset"], csv=csv))
    if rows.keys() != {instance_id(points) for _, points, _ in cases}:
        raise ValueError(f"{folder}: routes do not match the evaluated input")
    for _, points, _ in cases:
        row = rows[instance_id(points)]
        if integer:
            points = points * float(config["integer_scale"])
        tours = np.asarray(row["view_tours"])
        lengths = np.asarray(row["view_lengths"])
        if tours.shape != (8, len(points)) or not np.all(np.sort(tours, axis=1) == np.arange(len(points))):
            raise ValueError(f"Invalid candidate permutation: {row['id']}")
        rescored = path_lengths(points[tours], integer=integer, closed=True)
        selected = int(rescored.argmin())
        if (not np.array_equal(rescored, lengths) or row["windows"] != 0 or row["augmentation"] != selected
                or row["tour"] != row["view_tours"][selected] or row["length"] != rescored[selected]):
            raise ValueError(f"Invalid direct-construction output: {row['id']}")


def report(args):
    selection = json.loads((args.output / "selection.json").read_text())
    locked = json.loads((args.splits / "splits.json").read_text())
    results = {}
    expected = {"public": 128, "holdout-iridia": 200, "holdout-invit": 200}
    for name, count in expected.items():
        folder = args.output / "final" / name
        final = read_baseline(folder / "selected/routes.jsonl")
        official = read_baseline(folder / "official/routes.jsonl")
        verify_views(final, folder / "selected")
        verify_views(official, folder / "official")
        summary = json.loads((folder / "selected/summary.json").read_text())
        if len(final) != count or summary["valid_tours"] != count:
            raise ValueError(f"{name}: incomplete evaluation routes")
        if name != "public" and final.keys() != {row["id"] for row in locked["splits"][name]["instances"]}:
            raise ValueError(f"{name}: results do not match the locked split")
        row = {"selected_vs_lehd": summary,
               "official_vs_lehd": json.loads((folder / "official/summary.json").read_text()),
               "selected_vs_official": paired(final, official)}
        if name == "holdout-invit":
            lehd = read_baseline(folder / "lehd/routes.jsonl")
            row["groups"] = {}
            for family in FAMILIES:
                ids = [case["id"] for case in locked["splits"][name]["instances"] if case["family"] == family]
                row["groups"][family] = summarize([final[key] for key in ids], baseline=lehd)
            row["weakest_group"] = min(FAMILIES, key=lambda group: (
                row["groups"][group]["win_rate"], -row["groups"][group]["avg_aug_gap"]
            ))
        results[name] = row
    results["public"]["meets_win_threshold"] = results["public"]["selected_vs_lehd"]["wins"] >= 90
    write_json(args.output / "comparison.json", {"selected": selection["selected"], "results": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fit")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--dev-batch", type=int, default=8)
    p.add_argument("--decode-nodes", type=int, default=64000)
    p = sub.add_parser("select")
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("report")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--splits", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fit":
        fit(args)
    elif args.command == "select":
        select(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
