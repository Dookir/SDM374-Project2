"""Solve teacher-format EUC_2D TSP files and write one scored tour per line."""
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

from neural_tsp.data import instance_key
from neural_tsp.graph import validate_tour

ROOT = Path(__file__).resolve().parent


def read_coordinates(path):
    header, section, body = path.read_text().partition("NODE_COORD_SECTION")
    fields = dict(re.findall(r"^\s*([A-Z_]+)[ \t]*:[ \t]*([^\r\n]+)", header, re.MULTILINE))
    if not section or fields.get("TYPE", "").strip() != "TSP" or fields.get("EDGE_WEIGHT_TYPE", "").strip() != "EUC_2D":
        raise ValueError(f"{path}: expected a TSP with EUC_2D node coordinates")
    dimension = int(fields.get("DIMENSION", "0"))
    rows = {}
    for line in body.splitlines():
        line = line.strip()
        if line == "EOF":
            break
        if line:
            city, x, y = line.split()
            city = int(city)
            if city in rows:
                raise ValueError(f"{path}: duplicate city {city}")
            rows[city] = (x, y)
    if dimension < 3 or rows.keys() != set(range(1, dimension + 1)):
        raise ValueError(f"{path}: expected all {dimension} cities numbered from 1")
    return [rows[city] for city in range(1, dimension + 1)]


def euclidean_score(points, tour):
    route = validate_tour(tour, len(points)).tolist()
    total = 0
    for first, second in zip(route, route[1:] + route[:1]):
        x, y = points[first]
        a, b = points[second]
        squared = (x - a) ** 2 + (y - b) ** 2
        base = math.isqrt(squared.numerator // squared.denominator)
        total += base + (4 * squared.numerator >= (2 * base + 1) ** 2 * squared.denominator)
    return total


def exact_optimum(coordinates, points, executable, seconds, scratch):
    with tempfile.TemporaryDirectory(prefix="teacher-concorde-", dir=scratch) as directory:
        folder = Path(directory)
        content = [f"NAME: proof\nTYPE: TSP\nDIMENSION: {len(points)}\n",
                   "EDGE_WEIGHT_TYPE: EUC_2D\nNODE_COORD_SECTION\n"]
        content.extend(f"{i} {x} {y}\n" for i, (x, y) in enumerate(coordinates, 1))
        (folder / "problem.tsp").write_text("".join(content) + "EOF\n")
        result = subprocess.run([str(executable), "-s", "0", "-o", "proof.sol", "problem.tsp"],
                                cwd=folder, timeout=seconds, check=True, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        proof = re.search(r"^Optimal Solution:\s*(\d+)(?:\.0+)?\s*$", result.stdout, re.MULTILINE)
        if proof is None:
            raise RuntimeError(f"Concorde did not prove the optimum:\n{result.stdout[-1500:]}")
        dimension, *tour = map(int, (folder / "proof.sol").read_text().split())
        optimum = int(proof[1])
        if dimension != len(points) or euclidean_score(points, tour) != optimum:
            raise ValueError("Concorde's objective and independently scored tour differ")
        if optimum <= 0:
            raise ValueError("A percentage Gap requires a positive exact optimum")
        return optimum, [city + 1 for city in tour]


def score_routes(path, cases):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != len(cases):
        raise ValueError(f"{path}: expected {len(cases)} complete routes, got {len(rows)}")
    results = []
    for row, case in zip(rows, cases):
        if (row["name"], row["id"]) != (case["id"], case["coordinate_hash"]):
            raise ValueError(f"{path}: route order or coordinates differ from input")
        cost = euclidean_score(case["points"], row["tour"])
        optimum = case["optimum"]
        if cost < optimum:
            raise ValueError("Route length is below the proven optimum")
        results.append({"tour": [city + 1 for city in row["tour"]], "euc_2d_length": cost,
                        "gap_percent": 100 * (cost - optimum) / optimum, "seconds": row["seconds"]})
    return results


def write_results(path, rows):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        target = Path(handle.name)
        for row in rows:
            handle.write(" ".join(map(str, row["tour"])) + f" {row['gap_percent']:.2f}%\n")
    target.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instances", nargs="+", type=Path, help="Input paths in the required submission order")
    parser.add_argument("--output", type=Path, default=Path("instances/all_result.txt"))
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=ROOT / "repro/assets/checkpoints/reproducible")
    parser.add_argument("--lkh", type=Path, required=True)
    parser.add_argument("--concorde", type=Path, required=True, help="Exact reference solver for scoring")
    parser.add_argument("--exact-seconds", type=float, default=300, help="Concorde time limit per instance")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--eax", type=Path)
    parser.add_argument("--neurolkh", type=Path)
    parser.add_argument("--baseline-repo", type=Path)
    parser.add_argument("--baseline-weights", type=Path)
    args = parser.parse_args()
    if (args.baseline_repo is None) != (args.baseline_weights is None):
        parser.error("--baseline-repo and --baseline-weights must be supplied together")
    if not math.isfinite(args.exact_seconds) or args.exact_seconds <= 0:
        parser.error("--exact-seconds must be positive")

    output = args.output.resolve()
    baseline_path = output.with_name(f"{output.stem}_baseline{output.suffix}")
    comparison = output.with_name(f"{output.stem}_comparison.json")
    outputs = {output, comparison}
    if args.baseline_repo:
        outputs.add(baseline_path)
    if outputs.intersection(path.resolve() for path in args.instances):
        parser.error("Output paths must differ from input paths")
    scratch = args.scratch.resolve(strict=True)
    concorde = args.concorde.resolve(strict=True)
    checkpoint_dir = args.checkpoint_dir.resolve(strict=True)
    weights = [checkpoint_dir / "static.pt", checkpoint_dir / "region.pt"]
    checkpoints = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in weights}
    recipe = json.loads((ROOT / "repro/recipe.json").read_text())
    config = recipe["published_tsp1000_flags"]

    with tempfile.TemporaryDirectory(prefix="teacher-eval-", dir=scratch) as directory:
        work = Path(directory)
        dataset = work / "inputs.txt"
        cases = []
        with dataset.open("w") as handle:
            for index, path in enumerate(args.instances):
                coordinates = read_coordinates(path)
                points = [tuple(map(Fraction, row)) for row in coordinates]
                optimum, optimal_tour = exact_optimum(coordinates, points, concorde, args.exact_seconds, scratch)
                normalized = np.asarray(points, dtype=np.float64)
                normalized -= normalized.min(axis=0)
                scale = float(normalized.max())
                if not math.isfinite(scale) or scale <= 0:
                    raise ValueError(f"{path}: invalid coordinate range for inference")
                normalized /= scale
                key = f"case-{index}"
                cases.append({"id": key, "coordinate_hash": instance_key(normalized), "file": path.name,
                              "points": points, "optimum": optimum, "optimal_tour": optimal_tour})
                flat = ",".join(format(value, ".17g") for value in normalized.flat)
                handle.write(f"{key},{optimum / scale:.17g},{flat}\n")

        quality_dir = work / "quality"
        command = [sys.executable, "-B", str(ROOT / "test_tsp.py"), *config, "--seed", "0",
                   "--dataset", str(dataset), "--test_in_tsplib", "true", "--output", str(quality_dir),
                   "--checkpoint", str(weights[0]), "--region-checkpoint", str(weights[1]),
                   "--lkh", str(args.lkh.resolve(strict=True)), "--scratch", str(scratch)]
        for flag, value in (("--eax", args.eax), ("--neurolkh", args.neurolkh)):
            if value:
                command.extend([flag, str(value.resolve(strict=True))])
        subprocess.run(command, cwd=ROOT, check=True)
        quality = score_routes(quality_dir / "routes.jsonl", cases)
        baseline = None
        if args.baseline_repo:
            routes = work / "baseline" / "routes.jsonl"
            subprocess.run([sys.executable, "-B", "-m", "neural_tsp.lehd_baseline",
                            "--repo", str(args.baseline_repo.resolve(strict=True)),
                            "--weights", str(args.baseline_weights.resolve(strict=True)),
                            "--dataset", str(dataset), "--output", str(routes),
                            "--variant", "ttpl", "--tsplib", "--projection", "projection_1k"],
                           cwd=ROOT, check=True)
            baseline = score_routes(routes, cases)

    report = {"scoring": "TSPLIB EUC_2D", "reference": "Concorde proven optimum", "checkpoints": checkpoints,
              "instances": []}
    for index, case in enumerate(cases):
        result = {"file": case["file"], "dimension": len(case["points"]), "optimum_euc_2d": case["optimum"],
                  "optimal_tour": case["optimal_tour"], "project2": quality[index]}
        if baseline is not None:
            result["lehd_ttpl"] = baseline[index]
        report["instances"].append(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_results(output, quality)
    if baseline is not None:
        write_results(baseline_path, baseline)
    comparison.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(comparison.read_text(), end="")


if __name__ == "__main__":
    main()
