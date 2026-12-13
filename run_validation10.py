"""Decode SDM374 validation coordinates only. Score the saved views with score_validation10.py.

On the course GPU run with the Project 2 source on PYTHONPATH and --root /nfs1.
The input directory only needs inputs_xy.npz. No lengths or references are loaded.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from tsp_neural.checkpoints import sha256
from tsp_neural.closing_decode import ClosingSolver, replay
from tsp_neural.deep_decoder import DEEP_ASSETS, DeepDecoder, deep_weights_path
from tsp_neural.direct_decode import COURSE, SQUARE, DirectSolver
from tsp_neural.direct_lehd import DirectLEHD
from tsp_neural.scale_decoder import BASE, ScaleDecoder
from tsp_neural.tour_geometry import synchronize


def constructors(root, device):
    lehd = root / "checkpoints/lehd/tsp100/checkpoint-150.pt"
    net = DirectLEHD(root / "code/ttpl-d9687fc", lehd, dynamic=False)
    solver = ClosingSolver(baseline=DirectSolver(net.to(device).eval(), view_batch=8))
    yield "lehd_fused", solver, COURSE, {"lehd": sha256(lehd)}
    yield "lehd_aug8", solver, SQUARE, {"lehd": sha256(lehd)}
    path = deep_weights_path(root / "checkpoints/tsp-neural-research/deep", BASE)
    adapter = root / "outputs/tsp-d24-scale-v1/weights/scale-0900.pt"
    selection = json.loads((adapter.parents[1] / "selection.json").read_text())
    if sha256(path) != DEEP_ASSETS[BASE][2] or selection["candidate"] != "scale" or (
            sha256(adapter) != selection["checkpoints"]["scale"]["sha256"]):
        raise ValueError("D24 or scale checkpoint differs from the frozen selection")
    base = DeepDecoder(path, 24, 128).to(device).eval()
    yield "d24", ClosingSolver(base, view_batch=8), SQUARE, {"d24": sha256(path)}
    scale = ScaleDecoder.restore(path, adapter).to(device).eval()
    yield "d24_scale", ClosingSolver(scale, view_batch=8), SQUARE, {
        "d24": sha256(path), "scale": sha256(adapter)}


def decode(solver, mode, points):
    synchronize(solver.device)
    start = time.perf_counter()
    # The wrapper's coordinate lengths are not the validation metric. Export every view.
    row = solver.solve_many(points[None], mode=mode, metric="euclidean", include_views=True)[0]
    synchronize(solver.device)
    seconds = time.perf_counter() - start
    tours, actions = row["view_tours"], row["view_actions"]
    if len(tours) != (1 if mode == COURSE else 8) or len(actions) != len(tours):
        raise ValueError("Unexpected number of view outputs")
    for tour, edges in zip(tours, actions):
        if tour != replay(edges, len(points)) or tour[0] != 0:
            raise ValueError("The route does not replay the model actions")
    return dict(seconds=seconds, view_tours=tours, view_actions=actions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/nfs1"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    torch.manual_seed(3742040)
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    with np.load(args.inputs, allow_pickle=False) as raw:
        cases = {name: raw[name] for name in sorted(raw.files)}
    if len(cases) != 10 or any(x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != 2
                               or not np.isfinite(x).all() for x in cases.values()):
        raise ValueError("Expected ten finite FP32 coordinate arrays")
    args.output.mkdir(exist_ok=True, parents=True)
    warmup = np.random.default_rng(3742040).random((55, 2)).astype(np.float32)
    for model, solver, mode, hashes in constructors(args.root, args.device):
        result = dict(model=model, mode=mode, zero_based=True, rrc=0, weights=hashes,
                      inputs_sha256=sha256(args.inputs), torch=str(torch.__version__),
                      device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
                      cases={})
        decode(solver, mode, warmup)
        for name, xy in cases.items():
            row = decode(solver, mode, xy)
            result["cases"][name] = row
            print(model, name, len(xy), "cities", round(row["seconds"], 4), "sec", flush=True)
        tmp = args.output / (model + ".tmp")
        tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
        tmp.replace(args.output / (model + ".json"))


if __name__ == "__main__":
    main()
