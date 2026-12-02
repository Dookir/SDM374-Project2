"""Rebuild the three frozen checkpoints and verify their tensor bytes."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPRO = ROOT / "repro"


def verify_assets(assets, expected):
    manifest = assets / "SHA256SUMS"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != expected:
        raise ValueError("Asset manifest differs from the frozen release")
    paths = set()
    for entry in manifest.read_text().splitlines():
        digest, relative = entry.split("  ", 1)
        path = assets / relative
        if path in paths or assets not in path.resolve().parents:
            raise ValueError(f"Unexpected checksum path: {relative}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Asset checksum mismatch: {relative}")
        paths.add(path)
    if paths != {path for path in assets.rglob("*") if path.is_file()} - {assets / "SHA256SUMS"}:
        raise ValueError("The asset manifest must cover every file in the bundle")


def training_environment(deps):
    env = os.environ.copy()
    env.update(
        PYTHONHASHSEED="0",
        PYTHONNOUSERSITE="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONPATH=str(ROOT) if deps is None else os.pathsep.join((str(ROOT), str(deps))),
    )
    return env


def run(arguments, env, **kwargs):
    return subprocess.run([sys.executable, "-B", *arguments], cwd=ROOT, env=env, check=True, **kwargs)


def check_runtime(expected, env):
    probe = """import json, platform, numpy, scipy, torch
print(json.dumps(dict(python=platform.python_version(), torch=torch.__version__,
                      cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                      numpy=numpy.__version__, scipy=scipy.__version__,
                      gpu=torch.cuda.get_device_name(0))))
"""
    result = json.loads(run(["-c", probe], env, stdout=subprocess.PIPE, text=True).stdout)
    mismatches = [f"{key}: expected {value}, got {result[key]}"
                  for key, value in expected.items() if result[key] != value]
    if mismatches:
        raise ValueError("Training runtime differs from the lock:\n" + "\n".join(mismatches))
    return result


def tensor_digest(path):
    import torch

    network = torch.load(path, map_location="cpu")["network"]
    digest = hashlib.sha256()
    for name, tensor in sorted(network.items()):
        metadata = json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode("utf-8")
        digest.update(len(metadata).to_bytes(8, "little"))
        digest.update(metadata)
        digest.update(tensor.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def fit_options(stage):
    return ["--device", "cuda", "--deterministic", "--seed", str(stage["seed"])]


def region_fit(stage, env, training, validation, output, start=None):
    args = ["-m", "neural_tsp.train_regions", "fit",
            "--training", *(str(path) for path in training), "--validation", str(validation),
            "--output", str(output), "--epochs", str(stage["epochs"]),
            "--checkpoint-epoch", str(stage["checkpoint_epoch"]), "--attempts", str(stage["attempts"]),
            *fit_options(stage)]
    if start is not None:
        args += ["--start", str(start)]
    run(args, env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", default=REPRO / "assets", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory for trained checkpoints")
    parser.add_argument("--static-deps", type=Path, help="Optional site-packages overlay for the static stage")
    parser.add_argument("--region-deps", required=True, type=Path, help="Pinned NumPy/SciPy overlay for the region stages")
    args = parser.parse_args()
    assets = args.assets.resolve()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output directory already exists: {output}")
    recipe = json.loads((REPRO / "recipe.json").read_text())
    verify_assets(assets, recipe["asset_manifest_sha256"])
    runtime = recipe["runtime"]
    common = {key: runtime[key] for key in ("python", "torch", "cuda", "cudnn")}
    static_env = training_environment(args.static_deps.resolve() if args.static_deps else None)
    region_env = training_environment(args.region_deps.resolve())
    profiles = {
        "static": check_runtime({**common, **runtime["static"]}, static_env),
        "region": check_runtime({**common, **runtime["region"]}, region_env),
    }
    output.mkdir(parents=True)
    data = assets / "data"
    static = recipe["static"]
    run(["-m", "neural_tsp.train", "fit", "--data", str(data / "static"), "--output", str(output),
         "--static-epochs", str(static["epochs"]), "--static-checkpoint-epoch", str(static["checkpoint_epoch"]),
         "--learning-rate", str(static["learning_rate"]), "--validate-count", str(static["validate_count"]),
         *fit_options(static)], static_env)

    regional = data / "region"
    initial = output / "region-initial.pt"
    region_fit(recipe["region_initial"], region_env, [regional / "train"],
               regional / "validation-extra", initial)
    region_fit(recipe["region_final"], region_env, [regional / "train", regional / "mined"],
               regional / "validation-mined", output / "region.pt", start=initial)
    reports = {}
    for name in ("static.pt", "region-initial.pt", "region.pt"):
        trained = tensor_digest(output / name)
        expected = tensor_digest(assets / "checkpoints/reproducible" / name)
        reports[name] = {"tensor_sha256": trained, "reference_tensor_sha256": expected,
                         "bitwise_match": trained == expected}
    report = {"runtime": profiles, "checkpoints": reports}
    (output / "reproduction.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if not all(row["bitwise_match"] for row in reports.values()):
        raise SystemExit("One or more trained checkpoints differ from the reproducible reference")


if __name__ == "__main__":
    main()
