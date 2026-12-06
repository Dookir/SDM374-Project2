"""Coordinate-only benchmarks and teacher-format submissions."""
import argparse
import hashlib
import json
import math
from itertools import islice
from pathlib import Path
import time

import numpy as np
import torch

from .data import instance_id, read_tsp, ttpl_cases, write_json
from .model import load_head, load_policy
from .solver import NeuralSolver, path_lengths, synchronize, validate_tour


def concorde_references(path):
    with np.load(path, allow_pickle=False) as data:
        return {instance_id(points): float(path_lengths(points[validate_tour(tour, len(points))], closed=True))
                for points, tour in zip(data["coords"], data["opt_tours"])}


def read_baseline(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate instances in baseline")
    return result


def summarize(rows, average_individual=False, baseline=None):
    length = np.array([row["length"] for row in rows])
    reference = np.array([row["reference"] for row in rows])
    times = np.array([row["seconds"] for row in rows])
    result = {
        "instances": len(rows), "mean_length": float(length.mean()),
        "avg_aug_gap": float(100 * ((length / reference).mean() - 1 if average_individual else
                                    length.sum() / reference.sum() - 1)),
        "seconds_per_instance": float(times.mean()), "total_seconds": float(times.sum()),
        "mean_initial_length": sum(row["initial_length"] for row in rows) / len(rows),
        "windows_attempted": sum(row["windows"] for row in rows),
        "windows_accepted": sum(row["accepted_windows"] for row in rows),
    }
    if "concorde_reference" in rows[0]:
        result["concorde_gap"] = float(100 * (length.sum() / sum(row["concorde_reference"] for row in rows) - 1))
    if baseline is not None:
        baseline_lengths = np.array([baseline[row["id"]]["length"] for row in rows])
        diff = length - baseline_lengths
        baseline_ratio = ((baseline_lengths / reference).mean() if average_individual else
                          baseline_lengths.sum() / reference.sum())
        baseline_times = [baseline[row["id"]]["seconds"] for row in rows]
        wins = int((diff < -1e-8).sum())
        ties = int((abs(diff) <= 1e-8).sum())
        result.update(wins=wins, ties=ties, losses=len(rows) - wins - ties,
                      win_rate=wins / len(rows), required_wins=math.ceil(.70 * len(rows)),
                      baseline_avg_aug_gap=float(100 * (baseline_ratio - 1)),
                      baseline_seconds_per_instance=float(np.mean(baseline_times)),
                      within_paired_baseline_time=int((times <= baseline_times).sum()),
                      wins_within_paired_baseline_time=int(((times <= baseline_times) & (diff < -1e-8)).sum()))
    return result


def evaluation(args, solver):
    baseline = read_baseline(args.baseline_jsonl) if args.baseline_jsonl else None
    concorde = concorde_references(args.concorde_npz) if args.concorde_npz else None
    config = {key: str(value) for key, value in vars(args).items()
              if key != "resume" and (key not in {"lehd_repo", "construct_only", "geometry", "decode_nodes"} or value)}
    for key in ("checkpoint", "head", "geometry"):
        value = getattr(args, key, None)
        if value:
            config[key + "_sha256"] = hashlib.sha256(value.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "config.json"
    output = args.output / "routes.jsonl"
    rows = []
    if args.resume and config_path.exists() and output.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Resume requires the same configuration and checkpoint")
        for line in output.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break
        output.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_json(config_path, config)
    warmup = time.monotonic()
    warmup_points = np.random.default_rng(0).random((32, 2))
    if args.construct_only:
        solver.solve(warmup_points)
    else:
        solver.solve(warmup_points, augmentations=args.augmentations,
                     windows=min(args.windows, 16), policy=args.policy)
    synchronize(solver.device)
    warmup = time.monotonic() - warmup
    if solver.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(solver.device)
    completed = len(rows)
    cases = list(islice(ttpl_cases(args.dataset, args.csv), args.limit))
    if args.integer and baseline is not None:
        for _, coords, _ in cases:
            key = instance_id(coords)
            if key not in baseline:
                raise ValueError(f"{key}: instance missing from paired baseline")
            tour = validate_tour(np.asarray(baseline[key]["tour"]), len(coords))
            baseline[key]["length"] = path_lengths(
                (coords * args.integer_scale)[tour], integer=True, closed=True
            )
    if completed > len(cases) or any(row["id"] != instance_id(case[1])
                                    for row, case in zip(rows, cases)):
        raise ValueError("Saved route order does not match dataset")
    with output.open("a" if completed else "w") as stream:
        index = completed
        while index < len(cases):
            count = len(cases[index][1])
            group = []
            for case in cases[index:index + args.instance_batch]:
                if len(case[1]) != count:
                    break
                group.append(case)
            original = np.stack([case[1] for case in group])
            scoring = original * args.integer_scale if args.integer else original
            if args.construct_only:
                solved = solver.solve_many(scoring, integer=args.integer, include_views=True)
            else:
                solved = solver.solve_many(scoring, augmentations=args.augmentations,
                                           windows=args.windows, policy=args.policy, seed=args.seed + index,
                                           integer=args.integer, seconds=args.seconds)
            for (name, coords, reference), (tour, info), points in zip(group, solved, scoring):
                key = instance_id(coords)
                if not np.isfinite(reference) or reference <= 0:
                    raise ValueError(f"{name}: invalid reference length")
                if args.integer:
                    reference *= args.integer_scale
                length = float(path_lengths(points[tour], args.integer, closed=True))
                row = dict(info, name=name, id=key, tour=tour.tolist(), length=length,
                           reference=reference, gap_percent=100 * (length / reference - 1))
                if baseline is not None and key not in baseline:
                    raise ValueError(f"{name}: instance missing from paired baseline")
                if concorde is not None:
                    row["concorde_reference"] = concorde[key]
                rows.append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                index += 1
                if index % 8 == 0:
                    print(index, summarize(rows, args.csv, baseline), flush=True)
    if not rows:
        raise ValueError("Empty benchmark dataset")
    result = summarize(rows, args.csv, baseline)
    result["warmup_seconds"] = warmup
    if args.construct_only:
        result["valid_tours"] = len(rows)
    if solver.device.type == "cuda":
        result["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated(solver.device) / 2 ** 20
    write_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


def submission(args, solver):
    if args.references and len(args.references) != len(args.instances):
        raise ValueError("Supply one reference length per input in the same order")
    cases = []
    for index, path in enumerate(args.instances):
        coords = read_tsp(path)
        if args.construct_only:
            tour, info = solver.solve_many(coords[None], integer=True, include_views=True)[0]
            cases.append(dict(file=str(path), tour=(tour + 1).tolist(), length=info["initial_length"],
                              augmentation=info["augmentation"], view_lengths=info["view_lengths"],
                              view_tours=(np.asarray(info["view_tours"]) + 1).tolist()))
        else:
            tour, _ = solver.solve(coords, augmentations=args.augmentations, windows=args.windows,
                                   policy=args.policy, seed=args.seed + index, integer=True)
            cases.append(dict(file=str(path), tour=(tour + 1).tolist()))
    routes = args.output.with_suffix(".routes.json")
    write_json(routes, cases)
    if args.references:
        score_submission(routes, args.references, args.output)


def score_submission(routes, references, output):
    rows = json.loads(routes.read_text())
    if len(rows) != len(references) or any(not np.isfinite(ref) or ref <= 0 for ref in references):
        raise ValueError("Provide one positive reference length per instance in input order")
    lines = []
    for row, reference in zip(rows, references):
        coords = read_tsp(routes.resolve().parent / row["file"])
        tour = validate_tour(np.asarray(row["tour"], dtype=np.int64) - 1, len(coords))
        length = path_lengths(coords[tour], integer=True, closed=True)
        lines.append(" ".join(map(str, tour + 1)) + f" {100 * (length / reference - 1):.2f}%\n")
    temp = output.with_name(output.name + ".tmp")
    temp.write_text("".join(lines))
    temp.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("score")
    p.add_argument("--routes", type=Path, required=True)
    p.add_argument("--references", nargs="+", type=float, required=True)
    p.add_argument("--output", type=Path, required=True)
    for name in ("benchmark", "submit"):
        p = sub.add_parser(name)
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--head", type=Path)
        p.add_argument("--construct-only", action="store_true", help="Submit the shortest of eight constructed tours")
        p.add_argument("--geometry", type=Path, help="Geometry head checkpoint for --construct-only")
        p.add_argument("--decode-nodes", type=int, help="Maximum city tokens per construction batch")
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--device", default="cuda")
        p.add_argument("--amp", action="store_true")
        p.add_argument("--augmentations", type=int, choices=(1, 8))
        p.add_argument("--windows", type=int, default=0)
        p.add_argument("--window-batch", type=int, default=16)
        p.add_argument("--policy", choices=("random", "model"), default="random")
        p.add_argument("--seed", type=int, default=0)
        if name == "submit":
            p.add_argument("instances", type=Path, nargs="+")
            p.add_argument("--references", nargs="+", type=float)
        else:
            p.add_argument("--dataset", type=Path, required=True)
            p.add_argument("--csv", action="store_true")
            p.add_argument("--integer", action="store_true")
            p.add_argument("--integer-scale", type=float, default=1.0)
            p.add_argument("--limit", type=int)
            p.add_argument("--instance-batch", type=int, default=1)
            p.add_argument("--seconds", type=float)
            p.add_argument("--baseline-jsonl", type=Path)
            p.add_argument("--concorde-npz", type=Path)
            p.add_argument("--resume", action="store_true")
            p.add_argument("--lehd-repo", type=Path,
                           help="Evaluate the course TTPL/LEHD checkpoint with shared repair windows")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "score":
        return score_submission(args.routes, args.references, args.output)
    torch.set_num_threads(2)
    if args.construct_only:
        if (args.augmentations not in (None, 8) or args.head or args.windows or args.policy != "random"
                or getattr(args, "seconds", None) is not None or getattr(args, "lehd_repo", None)):
            parser.error("--construct-only requires eight views and zero reconstruction")
        from .construction import load_construction

        args.augmentations = 8
        if args.decode_nodes is not None and args.decode_nodes < 1:
            parser.error("--decode-nodes must be positive")
        solver = load_construction(args.checkpoint, args.device, args.geometry, args.amp,
                                   decode_nodes=args.decode_nodes or 12000)
    elif args.geometry or args.decode_nodes is not None:
        parser.error("--geometry and --decode-nodes require --construct-only")
    elif getattr(args, "lehd_repo", None):
        if args.amp or args.head or args.policy != "random" or args.augmentations != 8:
            parser.error("Course LEHD requires FP32, eight views, and random window selection")
        from .lehd import LEHDSolver

        solver = LEHDSolver(args.lehd_repo, args.checkpoint, args.device, args.window_batch)
    else:
        model = load_policy(args.checkpoint, args.device)
        head = load_head(args.head, args.device) if args.head else None
        solver = NeuralSolver(model, head, args.window_batch, args.amp)
    args.augmentations = args.augmentations or 1
    if args.command == "benchmark":
        if args.instance_batch < 1 or not np.isfinite(args.integer_scale) or args.integer_scale <= 0:
            parser.error("Instance batch and integer scale must be positive")
        evaluation(args, solver)
    else:
        submission(args, solver)


if __name__ == "__main__":
    main()
