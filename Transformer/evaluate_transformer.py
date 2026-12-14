"""Evaluate the standalone Transformer on TTPL synthetic text files.

Example (run from a directory containing TTPL's data/TSP folder):
    python evaluate_transformer.py --problem_size 1000 --projection projection_1k \
        --baseline-jsonl lehd/routes.jsonl --views 8 --output runs/d24

TTPL reference tours and optional zero-based LEHD tours are used only for scoring.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from submit_transformer import MODEL, load_solver
from tsp_neural.checkpoints import sha256
from tsp_neural.closing_decode import certify_output, distinct_cycles
from tsp_neural.direct_decode import SINGLE, SQUARE
from tsp_neural.direct_metrics import Cohort, gap, wtl
from tsp_neural.tour_geometry import path_lengths, synchronize, validate_tour, view


# Indices from tour_geometry.view. The first two subsets contain rotations only.
VIEWS = {1: (0,), 2: (0, 3), 4: (0, 5, 3, 6), 8: tuple(range(8))}
PUBLIC = Path("data/TSP/test/MCTS_tsp1000_test_concorde.txt")


def baseline_lengths(path, cohort):
    """Pair by coordinate digest, then remeasure each original LEHD tour."""
    by_id = {}
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["id"]
            if key in by_id:
                raise ValueError(f"Duplicate LEHD instance {key}")
            by_id[key] = row
    if set(by_id) != set(cohort.keys):
        raise ValueError("LEHD instance IDs must match the full input dataset")
    lengths = []
    for key, points, ref in zip(cohort.keys, cohort.points, cohort.references):
        row = by_id[key]
        tour = np.asarray(row["tour"])
        if tour.dtype.kind not in "iu" or row.get("windows", 0) != 0:
            raise ValueError(f"Expected an integer zero-reconstruction LEHD tour for {key}")
        length = path_lengths(points[validate_tour(tour, len(points))], closed=True)
        for field, expected in (("reference", ref), ("length", length)):
            if field in row and not np.isclose(float(row[field]), expected, atol=1e-8, rtol=0):
                raise ValueError(f"LEHD {field} differs from the TTPL coordinates for {key}")
        lengths.append(length)
    return np.asarray(lengths)


def decode(solver, coords, views):
    """Run exactly the requested views and select an unaltered original tour."""
    if views in (1, 8):
        return solver.solve_many(coords, mode=SINGLE if views == 1 else SQUARE, include_views=True)
    # SINGLE normalizes each transformed frame independently, just as SQUARE does.
    frames = np.stack([view(coords, v) for v in VIEWS[views]], axis=1)
    rows = solver.solve_many(frames.reshape(-1, coords.shape[1], 2), mode=SINGLE, include_views=True)
    if len(rows) != len(coords) * views:
        raise ValueError("Incomplete rotation batch")
    outputs = []
    for i, points in enumerate(coords):
        group = rows[i * views:(i + 1) * views]
        tours = [row["view_tours"][0] for row in group]
        lengths = path_lengths(points[np.asarray(tours)], closed=True)
        best = int(lengths.argmin())
        outputs.append(dict(group[best], tour=tours[best], length=float(lengths[best]), view=best,
                            distinct_tours=distinct_cycles(tours), view_tours=tours,
                            view_lengths=lengths.tolist(), view_actions=[r["view_actions"][0] for r in group]))
    return outputs


def evaluate(args):
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1) or args.problem_size < 3:
        raise ValueError("Expected positive batch size and limit and at least three cities")
    adapter_digest = sha256(args.adapter) if args.adapter else None
    variant = f"{MODEL}-{adapter_digest[:12]}" if args.adapter else MODEL
    directory = args.output or Path("outputs") / f"ttpl-{variant}-{args.views}views"
    inputs = {path.resolve() for path in (args.dataset, args.baseline_jsonl, args.adapter) if path}
    if any((directory / key).resolve() in inputs for key in ("routes.jsonl", "summary.json")):
        raise ValueError("Use an output directory distinct from the input files")
    cohort = Cohort.read(args.dataset)
    if cohort.points.shape[1] != args.problem_size or not np.isfinite(cohort.points).all():
        raise ValueError("Expected finite TTPL coordinates matching --problem_size")
    base = baseline_lengths(args.baseline_jsonl, cohort) if args.baseline_jsonl else None
    count = min(len(cohort.keys), args.limit or len(cohort.keys))
    references = cohort.references[:count]
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    solver = load_solver(args.device, adapter=args.adapter)
    device = solver.device
    directory.mkdir(parents=True, exist_ok=True)
    lengths = []
    timings = []
    with TemporaryDirectory(dir=directory) as temp:
        routes = Path(temp) / "routes.jsonl"
        # Charge only synchronized inference, including view creation and raw-distance selection.
        decode(solver, cohort.points[:1], args.views)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with routes.open("w") as stream:
            for start in range(0, count, args.batch_size):
                points = cohort.points[start:min(count, start + args.batch_size)]
                synchronize(device)
                then = time.perf_counter()
                outputs = decode(solver, points, args.views)
                synchronize(device)
                seconds = time.perf_counter() - then
                if len(outputs) != len(points):
                    raise ValueError("Incomplete output batch")
                timings.append(dict(offset=start, size=len(points), seconds=seconds))
                for i, (coords, row) in enumerate(zip(points, outputs), start):
                    certify_output(coords, row, args.views, "euclidean")
                    row.update(id=cohort.keys[i], windows=0, reference=float(references[i]),
                               seconds=seconds / len(points), view_indices=VIEWS[args.views])
                    if base is not None:
                        row["baseline_length"] = float(base[i])
                    lengths.append(row["length"])
                    stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                stream.flush()
                print(f"{len(lengths)}/{count} certified, batch {seconds:.3f} s", flush=True)
        elapsed = sum(t["seconds"] for t in timings)
        lengths = np.asarray(lengths)
        summary = dict(model=variant, adapter_sha256=adapter_digest, problem_size=args.problem_size, instances=count,
                       dataset_sha256=sha256(args.dataset), metric="euclidean",
                       views=args.views, view_indices=VIEWS[args.views], reconstruction_budget=0,
                       projection_applied=False, valid_tours=count, mean_length=float(lengths.mean()),
                       mean_reference=float(references.mean()), avg_aug_gap=gap(lengths, references),
                       device=str(device), torch_version=torch.__version__, batch_size=args.batch_size,
                       batches=timings, batch_seconds=elapsed, seconds_per_instance=elapsed / count,
                       instances_per_second=count / elapsed, routes_sha256=sha256(routes))
        if device.type == "cuda":
            summary.update(gpu=torch.cuda.get_device_name(device),
                           peak_cuda_mib=torch.cuda.max_memory_allocated(device) / 2**20)
        if base is not None:
            summary.update(baseline_sha256=sha256(args.baseline_jsonl),
                           baseline_avg_aug_gap=gap(base[:count], references),
                           **wtl(lengths - base[:count]))
        target = Path(temp) / "summary.json"
        target.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        routes.replace(directory / routes.name)
        target.replace(directory / target.name)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=PUBLIC, help=f"TTPL synthetic text file (default {PUBLIC})")
    parser.add_argument("--problem_size", "--problem-size", type=int, default=1000)
    parser.add_argument("--projection", choices=("projection_1k",),
                        help="TTPL CLI compatibility only. The Transformer does not apply LEHD projection.")
    parser.add_argument("--RRC_budget", choices=(0,), type=int, default=0)
    parser.add_argument("--views", type=int, default=8, choices=tuple(VIEWS))
    parser.add_argument("--baseline-jsonl", type=Path, help="Full LEHD file containing id and zero-based tour")
    parser.add_argument("--adapter", type=Path, help="Optional trained D24 head")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Evaluate the first N input rows")
    parser.add_argument("--output", type=Path, help="Directory for routes.jsonl and summary.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.projection:
        print("TTPL compatibility flag accepted. No LEHD projection is applied.")
    try:
        result = evaluate(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(f"avg_aug_gap = {result['avg_aug_gap']:.6f}%")
    if args.baseline_jsonl:
        print(f"LEHD avg_aug_gap = {result['baseline_avg_aug_gap']:.6f}%")
        print(f"W/T/L = {result['wins']}/{result['ties']}/{result['losses']}")
    return result


if __name__ == "__main__":
    main()
