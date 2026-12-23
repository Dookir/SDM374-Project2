"""Decode the course's 10 FP32 inputs, then score with its official integer matrices."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from submit_transformer import load_solver
from tsp_neural.checkpoints import sha256
from tsp_neural.closing_decode import replay
from tsp_neural.tour_geometry import synchronize
from score_validation10 import (D24_MODELS, WEIGHTS, check_run, primary_model,
                                report_cases, score, select_views)


ROOT = Path(__file__).resolve().parent


def decode(solver, points):
    synchronize(solver.device)
    start = time.perf_counter()
    # The coordinate-only wrapper cannot rank GEO or EXPLICIT tours. Keep all views.
    row = solver.solve_many(points[None], mode="square", metric="euclidean", include_views=True)[0]
    synchronize(solver.device)
    seconds = time.perf_counter() - start
    tours, actions = row["view_tours"], row["view_actions"]
    if len(tours) != 8 or len(actions) != 8:
        raise ValueError("Expected eight independent view outputs")
    for tour, edges in zip(tours, actions):
        if tour != replay(edges, len(points)) or tour[0] != 0:
            raise ValueError("The route does not replay the model actions")
    return dict(seconds=seconds, view_tours=tours, view_actions=actions,
                **{k: row[k] for k in ("view_ids", "strategy_codes") if k in row})


def generate(inputs, raw_dir, models, device):
    torch.manual_seed(3742040)
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    with np.load(inputs, allow_pickle=False) as raw:
        cases = {name: raw[name] for name in sorted(raw.files)}
    if not cases or any(x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != 2
                        or len(x) < 3 or not np.isfinite(x).all() for x in cases.values()):
        raise ValueError("Expected non-empty finite FP32 coordinate arrays")
    raw_dir.mkdir(exist_ok=True, parents=True)
    warmup = np.random.default_rng(3742040).random((55, 2)).astype(np.float32)
    for model in models:
        # Explicitly keep the historical D24 controls independent of the submission default.
        if model == "d24_scale":
            adapter = ROOT / "weights/scale-0900.pt"
            if sha256(adapter) != WEIGHTS[model]["scale"]:
                raise ValueError("Unexpected calibration weights")
            solver = load_solver(device, adapter=adapter)
        elif model == "d24":
            solver = load_solver(device, model="base")
        elif model == "multi":
            if sha256(ROOT / "weights/multi.pt") != WEIGHTS[model]["multi"]:
                raise ValueError("Unexpected Multi weights")
            solver = load_solver(device, model="multi")
        else:
            raise ValueError(f"Unknown model: {model}")
        result = dict(model=model, mode="square", zero_based=True, rrc=0, weights=WEIGHTS[model],
                      inputs_sha256=sha256(inputs), torch=str(torch.__version__),
                      device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
                      cases={})
        decode(solver, warmup)
        for name, xy in cases.items():
            row = decode(solver, xy)
            result["cases"][name] = row
            print(model, name, len(xy), "cities", round(row["seconds"], 4), "sec", flush=True)
        tmp = raw_dir / (model + ".tmp")
        tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
        tmp.replace(raw_dir / (model + ".json"))
        del solver


class MatrixMetric:
    @staticmethod
    def tour_length(tour, matrix):
        order = np.asarray(tour, dtype=np.int64) - 1
        return int(matrix[order, np.roll(order, -1)].sum(dtype=np.int64))


def export_unscored(data, output, models):
    """Select raw tours using only distances, without importing a grader or reading a reference."""
    digest = sha256(data / "inputs_xy.npz")
    with np.load(data / "distances.npz", allow_pickle=False) as matrices:
        for model in models:
            raw = json.loads((output / "raw" / (model + ".json")).read_text(encoding="utf-8"))
            check_run(raw, model, digest, matrices.files)
            tours, cases = {}, []
            for name, row in raw["cases"].items():
                matrix = matrices[name]
                n = len(row["view_tours"][0])
                if (matrix.shape != (n, n) or matrix.dtype.kind not in "iu" or
                        not np.array_equal(matrix, matrix.T) or np.any(matrix.diagonal())
                        or np.any(matrix < 0)):
                    raise ValueError(f"Invalid distance matrix for {name}")
                tours[name], _, info = select_views(row, 8, matrix, MatrixMetric)
                cases.append((name, info["lengths"][info["view_index_zero_based"]], row["seconds"], None))
            target = output / (model + "_tours.json")
            tmp = target.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(tours, indent=2) + "\n", encoding="utf-8")
            tmp.replace(target)
            report_cases(output, model, cases, primary_model(models))
            print(f"Saved {len(tours)} unscored, one-based routes to {target}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Folder containing inputs_xy.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/validation10")
    parser.add_argument("--models", choices=D24_MODELS, nargs="+", default=("multi",),
                        help="Default: multi. Use d24 and d24_scale for historical controls.")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--lehd-raw", type=Path, help="Compare against recorded LEHD outputs, e.g. validation10/raw")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--predict-only", action="store_true",
                      help="Use both NPZ files to export 1-based tour JSON without the CSV or evaluator")
    mode.add_argument("--decode-only", action="store_true", help="Only read inputs_xy.npz and write raw outputs")
    args = parser.parse_args(argv)
    if (args.decode_only or args.predict_only) and args.lehd_raw:
        parser.error("--lehd-raw applies during scoring only")
    if len(set(args.models)) != len(args.models):
        parser.error("Each model can only be specified once")
    if (args.output / "raw").resolve() == (ROOT / "validation10/raw").resolve():
        parser.error("Choose a fresh output directory to preserve the archived tours")
    generate(args.data / "inputs_xy.npz", args.output / "raw", args.models, args.device)
    if args.decode_only:
        return
    if args.predict_only or not (args.data / "reference.csv").is_file():
        if not args.predict_only:
            print("No reference.csv supplied. Reporting closed tour lengths without Gap.")
        export_unscored(args.data, args.output, args.models)
    else:
        score(args.data, args.output, args.output / "raw", args.models, args.lehd_raw)


if __name__ == "__main__":
    main()
