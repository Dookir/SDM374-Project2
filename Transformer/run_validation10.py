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
from score_validation10 import D24_MODELS, WEIGHTS, score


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
    return dict(seconds=seconds, view_tours=tours, view_actions=actions)


def generate(inputs, raw_dir, models, device):
    torch.manual_seed(3742040)
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    with np.load(inputs, allow_pickle=False) as raw:
        cases = {name: raw[name] for name in sorted(raw.files)}
    if len(cases) != 10 or any(x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != 2
                               or len(x) < 3 or not np.isfinite(x).all() for x in cases.values()):
        raise ValueError("Expected ten finite FP32 coordinate arrays")
    raw_dir.mkdir(exist_ok=True, parents=True)
    warmup = np.random.default_rng(3742040).random((55, 2)).astype(np.float32)
    for model in models:
        adapter = ROOT / "weights/scale-0900.pt" if model == "d24_scale" else None
        if adapter is not None and sha256(adapter) != WEIGHTS[model]["scale"]:
            raise ValueError("Unexpected calibration weights")
        # load_solver verifies the backbone checksum before loading it.
        solver = load_solver(device, adapter=adapter)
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Folder containing inputs_xy.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/validation10")
    parser.add_argument("--models", choices=D24_MODELS, nargs="+", default=D24_MODELS)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--lehd-raw", type=Path, help="Compare against recorded LEHD outputs, e.g. validation10/raw")
    parser.add_argument("--decode-only", action="store_true", help="Only read inputs_xy.npz and write raw outputs")
    args = parser.parse_args(argv)
    if args.decode_only and args.lehd_raw:
        parser.error("--lehd-raw applies during scoring only")
    if len(set(args.models)) != len(args.models):
        parser.error("Each model can only be specified once")
    if (args.output / "raw").resolve() == (ROOT / "validation10/raw").resolve():
        parser.error("Choose a fresh output directory to preserve the archived tours")
    generate(args.data / "inputs_xy.npz", args.output / "raw", args.models, args.device)
    if not args.decode_only:
        score(args.data, args.output, args.output / "raw", args.models, args.lehd_raw)


if __name__ == "__main__":
    main()
