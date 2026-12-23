"""SDM374 TTPL evaluator for synthetic and mixed-size TSPLIB text inputs.

D24 uses its own normalization, full candidate set and independent views.
Reference tours and lengths are used only for scoring.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from submit_transformer import MODEL, add_model_args, load_solver, resolve_model
from tsp_neural.checkpoints import sha256
from tsp_neural.data import instance_id, ttpl_cases
from tsp_neural.closing_decode import certify_output, distinct_cycles
from tsp_neural.direct_decode import SINGLE, SQUARE
from tsp_neural.direct_metrics import Cohort, gap, wtl
from tsp_neural.reporting import print_result, write_report
from tsp_neural.tour_geometry import path_lengths, synchronize, validate_tour, view


# Indices from tour_geometry.view. The first two subsets contain rotations only.
VIEWS = {1: (0,), 2: (0, 3), 4: (0, 5, 3, 6), 8: tuple(range(8))}
ROOT = Path(__file__).resolve().parent
FILES = {
    1000: "MCTS_tsp1000_test_concorde.txt",
    5000: "test_tsp5000_lkh3_n16.txt",
    10000: "MCTS_tsp10000_test_concorde.txt",
    50000: "test_tsp50000_lkh3_n16.txt",
    100000: "test_tsp100000_lkh3_n16.txt",
    0: "TSPlib_scale_ge_1K_n33_ascending.txt",
}


def default_dataset(size):
    if size not in FILES:
        raise ValueError("Use --dataset for a custom problem size")
    dirs = [ROOT / "lehd/TSP/data/test", ROOT / "data/TSP/test",
            Path.cwd() / "data/TSP/test", Path.cwd() / "data/test"]
    for d in dirs:
        candidate = d / FILES[size]
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Place the TTPL file at {dirs[0] / FILES[size]} or supply --dataset PATH")


def tsplib_cohort(path):
    # TTPL stores real-valued coordinates and reference costs in the same units.
    # The 33 instances have different sizes. Keep them as separate arrays.
    rows = list(ttpl_cases(path, csv=True))
    if not rows:
        raise ValueError("Empty TTPL TSPLIB file")
    names, coords, refs = zip(*rows)
    if any(len(p) < 3 or not np.isfinite(p).all() for p in coords):
        raise ValueError("Expected at least three finite cities per instance")
    refs = np.asarray(refs, dtype=np.float64)
    if not np.isfinite(refs).all() or (refs <= 0).any():
        raise ValueError("TSPLIB requires a positive finite reference per instance")
    return Cohort([instance_id(p) for p in coords], list(coords), refs, list(names), "euclidean")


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
    if len(set(cohort.keys)) != len(cohort.keys) or set(by_id) != set(cohort.keys):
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
    model = resolve_model(getattr(args, "model", None), args.adapter)
    if model == "multi" and args.views != 8:
        raise ValueError(f"--model {model} requires --views 8")
    tsplib = args.test_in_tsplib
    if tsplib != (args.problem_size == 0):
        raise ValueError("Use --problem_size 0 together with --test_in_tsplib True")
    if args.RRC_budget != 0 or args.random_insertion:
        raise ValueError("Only direct neural construction is supported. Disable RRC and random insertion.")
    if args.cuda_device_num < 0:
        raise ValueError("Expected a nonnegative CUDA device index")
    if args.device == "cuda":
        if not torch.cuda.is_available() or args.cuda_device_num >= torch.cuda.device_count():
            raise ValueError("Requested CUDA device is unavailable. Use --device cpu.")
        torch.cuda.set_device(args.cuda_device_num)
    if args.model_load_epoch != 150 or args.model_load_path != "result/TSP100_model":
        raise ValueError("Custom LEHD weights cannot be loaded into D24. Use --adapter for a D24 head.")
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1) or (not tsplib and args.problem_size < 3):
        raise ValueError("Expected positive batch size and limit and at least three cities")
    if args.dataset is None:
        args.dataset = default_dataset(args.problem_size)
    batch_size = 1 if tsplib else args.batch_size
    adapter_digest = sha256(args.adapter) if args.adapter else None
    variant = MODEL if model == "base" else f"{MODEL}-{model}"
    if args.adapter:
        variant = f"{MODEL}-{adapter_digest[:12]}"
    elif model == "multi":
        adapter_digest = sha256(args.lab_weights / "multi.pt")
    directory = args.output or Path("outputs") / f"ttpl-{args.problem_size}-{variant}-{args.views}views"
    inputs = {path.resolve() for path in (args.dataset, args.baseline_jsonl, args.adapter) if path}
    if any((directory / key).resolve() in inputs for key in ("routes.jsonl", "summary.json", "all_length.txt")):
        raise ValueError("Use an output directory distinct from the input files")
    cohort = tsplib_cohort(args.dataset) if tsplib else Cohort.read(args.dataset)
    if not tsplib and (cohort.points.shape[1] != args.problem_size or not np.isfinite(cohort.points).all()):
        raise ValueError("Expected finite TTPL coordinates matching --problem_size")
    base = baseline_lengths(args.baseline_jsonl, cohort) if args.baseline_jsonl else None
    count = min(len(cohort.keys), args.limit or len(cohort.keys))
    references = cohort.references[:count]
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    solver = load_solver(args.device, adapter=args.adapter, model=model, lab_weights=getattr(args, "lab_weights", None))
    device = solver.device
    directory.mkdir(parents=True, exist_ok=True)
    lengths = []
    timings = []
    details = []
    view_indices = VIEWS[args.views]
    with TemporaryDirectory(dir=directory) as temp:
        routes = Path(temp) / "routes.jsonl"
        # Charge only synchronized inference, including view creation and raw-distance selection.
        if count > 1:
            decode(solver, np.asarray(cohort.points[:1]), args.views)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with routes.open("w") as stream:
            for start in range(0, count, batch_size):
                points = np.asarray(cohort.points[start:min(count, start + batch_size)])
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
                    # Preserve the exact order and strategy identifiers used to construct the tours.
                    indices = tuple(row.get("view_ids", VIEWS[args.views]))
                    if i == 0:
                        view_indices = indices
                    elif view_indices != indices:
                        view_indices = None
                    # Multi synchronizes and times each instance inside solve_many.
                    # Legacy solvers share batched work across several input graphs.
                    if model != "multi" or row.get("seconds") is None:
                        row["seconds"] = seconds / len(points)
                        averaged = len(points) > 1
                    else:
                        averaged = False
                    row.update(id=cohort.keys[i], windows=0, reference=float(references[i]),
                               seconds_source="batch_mean" if averaged else "instance", view_indices=indices)
                    if tsplib:
                        row.update(name=cohort.families[i], cities=len(coords))
                    if base is not None:
                        row["baseline_length"] = float(base[i])
                    name = f"{i + 1} {row.get('name', row['id'])}"
                    if averaged:
                        name += " [batch mean]"
                    details.append((name, row["length"], row["seconds"], row["reference"]))
                    print_result(*details[-1])
                    lengths.append(row["length"])
                    stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                stream.flush()
                print(f"{len(lengths)}/{count} certified, batch {seconds:.3f} s", flush=True)
        elapsed = sum(t["seconds"] for t in timings)
        lengths = np.asarray(lengths)
        summary = dict(model=variant, adapter_sha256=adapter_digest, problem_size=args.problem_size, instances=count,
                       dataset_sha256=sha256(args.dataset), metric="euclidean",
                       views=args.views, view_indices=view_indices, reconstruction_budget=0,
                       projection_applied=False, valid_tours=count, mean_length=float(lengths.mean()),
                       mean_reference=float(references.mean()), avg_aug_gap=gap(lengths, references, per_instance=tsplib),
                       test_in_tsplib=tsplib, projection_argument=args.projection,
                       aggregation="mean_per_instance" if tsplib else "ratio_of_totals",
                       device=str(device), torch_version=torch.__version__, batch_size=batch_size,
                       batches=timings, batch_seconds=elapsed, seconds_per_instance=elapsed / count,
                       instances_per_second=count / elapsed, routes_sha256=sha256(routes))
        if device.type == "cuda":
            summary.update(gpu=torch.cuda.get_device_name(device),
                           peak_cuda_mib=torch.cuda.max_memory_allocated(device) / 2**20)
        if base is not None:
            summary.update(baseline_sha256=sha256(args.baseline_jsonl),
                           baseline_avg_aug_gap=gap(base[:count], references, per_instance=tsplib),
                           **wtl(lengths - base[:count]))
        target = Path(temp) / "summary.json"
        target.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        write_report(directory / "all_length.txt", details)
        routes.replace(directory / routes.name)
        target.replace(directory / target.name)
    return summary


def boolean(text):
    value = str(text).lower()
    if value in ("true", "1"):
        return True
    if value in ("false", "0"):
        return False
    raise argparse.ArgumentTypeError("Use True or False")


def add_common_args(parser):
    """TTPL argument names plus explicit D24 and evaluation controls."""
    parser.add_argument("--problem_size", "--problem-size", type=int, default=1000)
    parser.add_argument("--test_in_tsplib", type=boolean, default=False)
    parser.add_argument("--cuda_device_num", type=int, default=0)
    parser.add_argument("--projection", default="projection_1k")
    parser.add_argument("--RRC_budget", type=int, default=0)
    parser.add_argument("--RRC_range", type=int, default=1000)
    parser.add_argument("--random_insertion", type=boolean, default=False)
    parser.add_argument("--knearest", type=boolean, default=True)
    parser.add_argument("--k_nearest_nodes", type=int, default=100)
    parser.add_argument("--coor_projection", type=boolean, default=True)
    parser.add_argument("--counter_current", type=int, default=0)
    parser.add_argument("--MVDF", type=boolean, default=True)
    parser.add_argument("--model_load_epoch", type=int, default=150)
    parser.add_argument("--model_load_path", default="result/TSP100_model")
    parser.add_argument("--dataset", type=Path, help="Override the course data/test file")
    parser.add_argument("--views", type=int, default=8, choices=tuple(VIEWS),
                        help="Number of views (default: 8, required for Multi)")
    parser.add_argument("--baseline-jsonl", type=Path, help="Complete LEHD records with id and zero-based tour")
    add_model_args(parser)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Evaluate the first N input rows")
    parser.add_argument("--output", type=Path, help="Directory for all_length.txt, routes.jsonl and summary.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def run(args):
    model = resolve_model(getattr(args, "model", None), args.adapter)
    label = "D24-W128" if model == "base" else f"D24-W128/{model}"
    print(f"{label}, {args.views} independent view(s), full candidates, no reconstruction. "
          "LEHD projection, shortlist and MVDF flags are accepted for CLI compatibility only.")
    result = evaluate(args)
    print(" *** Test Done *** ")
    if args.test_in_tsplib:
        print(f" Average Gap: {result['avg_aug_gap']:.4f}%")
    else:
        print(f" Teacher SCORE: {result['mean_reference']:.4f} ")
        print(f" Student SCORE: {result['mean_length']:.4f} ")
        print(f" Gap: {result['avg_aug_gap']:.4f}%")
    print(f"avg_aug_gap = {result['avg_aug_gap']:.6f}%")
    if args.baseline_jsonl:
        print(f"LEHD avg_aug_gap = {result['baseline_avg_aug_gap']:.6f}%")
        print(f"W/T/L = {result['wins']}/{result['ties']}/{result['losses']}")
    return result


def main_test(args, **kwargs):
    """Match TTPL's three return values, including its distinct TSPLIB units."""
    if kwargs.get("projection") is not None:
        raise ValueError("This D24 solver does not apply custom LEHD projection functions")
    options = add_common_args(argparse.ArgumentParser()).parse_args([])
    vars(options).update(vars(args))
    result = run(options)
    value = result["avg_aug_gap"]
    return result["mean_reference"], result["mean_length"], value / 100 if options.test_in_tsplib else value


def main(argv=None):
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
