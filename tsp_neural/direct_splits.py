"""Freeze fresh IRIDIA/INViT holdouts while retaining the original development sets."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np

from .construction_data import FAMILIES, format_case, invit_cases, iridia_cases, sha256
from .data import instance_id, read_tsp, split_key, ttpl_cases, write_json

SEED = 3742027
DEV = ("dev-uniform", "dev-invit")
HOLDOUT = ("holdout-iridia", "holdout-invit")


def checked_file(path, checksum):
    if not path.is_file() or sha256(path) != checksum:
        raise ValueError(f"Missing or changed split input: {path}")


def verify_manifest(folder, manifest):
    for name, group in manifest["splits"].items():
        checked_file(folder / f"{name}.txt", group["sha256"])
    for name, checksum in manifest["source_sha256"].items():
        checked_file(Path(name), checksum)


def atomic_bytes(path, content):
    temp = path.with_suffix(".tmp")
    temp.write_bytes(content)
    temp.replace(path)


def orbit_key(points):
    """Square symmetries plus multiples of 45 degrees, with scale and order removed."""
    # A 45-degree rotation multiplied by sqrt(2). Normalization removes this scale.
    x, y = np.asarray(points, dtype=np.float64).T
    diagonal = np.column_stack((x - y, x + y))
    return min(split_key(points), split_key(diagonal))


def fresh_sample(pool, count, seen, rng):
    rows = []
    for index in rng.permutation(len(pool)):
        row = pool[index]
        key = orbit_key(row.points)
        if key not in seen:
            seen.add(key)
            rows.append(row)
            if len(rows) == count:
                return rows
    raise ValueError(f"Found {len(rows)} of {count} eligible fresh instances")


def add_coordinates(paths, seen):
    # Most source arrays are nested subsets of the teacher pool. Hash each raw city set once.
    raw_ids = set()

    def add(points):
        if points.shape == (1000, 2):
            key = instance_id(points)
            if key not in raw_ids:
                raw_ids.add(key)
                seen.add(orbit_key(points))

    for path in paths:
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                if "coords" in archive.files:
                    for points in archive["coords"]:
                        add(points)
                else:
                    add(archive["points"])
        elif path.suffix == ".tsp":
            add(read_tsp(path))
        else:
            with path.open() as stream:
                csv = "output" not in stream.readline()
            for _, points, _ in ttpl_cases(path, csv=csv):
                add(points)
    return len(raw_ids)


def build(root, output):
    data = root / "datasets"
    iridia, invit = data / "iridia-rue", data / "invit-msvdrp"
    prior_dir = data / "tsp-neural-direct/splits"
    previous = prior_dir / "splits.json"
    prior = json.loads(previous.read_text())
    verify_manifest(prior_dir, prior)
    expected = dict(zip((*DEV, *HOLDOUT), (64, 64, 200, 200)))
    if {name: len(group["instances"]) for name, group in prior["splits"].items()} != expected:
        raise ValueError("Unrecognized previous development or holdout manifest")

    ttpl = data / "ttpl/data/TSP"
    old_iridia = [iridia / name / "manifest.json" for name in ("validation200", "validation-new100")]
    old_invit = invit / "tsp1000-holdout200/manifest.json"
    coordinate_sources = [
        data / "tsp-neural-v2/teachers.npz", data / "tsp-neural-direct/revised/revised.npz",
        data / "tsp-neural-v2/public-subset.npz", data / "maskco/tsp1000_concorde_23.11812.npz",
        ttpl / "val/validation_TSP1000_n128.txt", ttpl / "test/MCTS_tsp1000_test_concorde.txt",
        ttpl / "test/TSPlib_scale_ge_1K_n33_ascending.txt", data / "lehd/test_TSP1000_n128.txt",
        *(path.parent / "instances.txt" for path in old_iridia),
        old_invit.parent / "instances.txt",
        *sorted((data / "neural-tsp").glob("*/train-*.npz")),
        *sorted((root / "code/tsp-neural-direct/instances").glob("*.tsp")),
        *(prior_dir / f"{name}.txt" for name in expected),
    ]
    seen = set()
    known_raw = add_coordinates(coordinate_sources, seen)
    # Historical region files record a generation seed, with one of four public
    # synthetic distributions. Exclude all four thousand-city graphs for each seed.
    from neural_tsp.data import synthetic
    region_files = sorted((data / "neural-tsp/quality-v1").glob("*/*.pt"))
    for seed in sorted({int(path.stem) for path in region_files}):
        for distribution in range(4):
            seen.add(orbit_key(synthetic(seed, 1000, distribution)))
    excluded_key_count = len(seen)

    # Published instance IDs provide a second exclusion even if an earlier export
    # rounded coordinates differently.
    blocked_uniform = {row["name"] for path in old_iridia
                       for row in json.loads(path.read_text())["instances"]}
    blocked_nonuniform = {(row["distribution"], str(row["published_row_1based"]))
                          for row in json.loads(old_invit.read_text())["instances"]}
    blocked_uniform.update(row["name"] for row in prior["splits"]["holdout-iridia"]["instances"])
    for name in ("dev-invit", "holdout-invit"):
        blocked_nonuniform.update((row["family"], row["name"]) for row in prior["splits"][name]["instances"])

    rng = np.random.default_rng(SEED)
    uniform_pool = [row for row in iridia_cases(iridia) if row.name not in blocked_uniform]
    uniforms = fresh_sample(uniform_pool, 200, seen, rng)
    groups = invit_cases(invit)
    nonuniforms = []
    for family in FAMILIES:
        pool = [row for row in groups[family] if (family, row.name) not in blocked_nonuniform]
        nonuniforms.extend(fresh_sample(pool, 50, seen, rng))

    splits = {}
    for name in DEV:
        atomic_bytes(output / f"{name}.txt", (prior_dir / f"{name}.txt").read_bytes())
        splits[name] = prior["splits"][name]
    for name, rows in zip(HOLDOUT, (uniforms, nonuniforms)):
        path = output / f"{name}.txt"
        content = "".join(format_case(row, csv=(name == "holdout-iridia")) for row in rows)
        atomic_bytes(path, content.encode())
        splits[name] = {"sha256": sha256(path), "instances": [
            {"name": row.name, "family": row.family, "id": instance_id(row.points),
             "split_key": split_key(row.points), "orbit_key": orbit_key(row.points), "reference": row.reference} for row in rows
        ]}
    inputs = set(coordinate_sources + region_files + old_iridia + [old_invit, previous])
    sources = dict(prior["source_sha256"])
    for path in sorted(inputs):
        if str(path) not in sources:
            sources[str(path)] = sha256(path)
    write_json(output / "splits.json", {"seed": SEED, "symmetry": "dihedral-16", "previous": str(previous), "splits": splits,
               "source_sha256": sources, "known_raw_thousand_city_graphs": known_raw,
               "excluded_coordinate_keys": excluded_key_count})


def lock_splits(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".split.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        path = output / "splits.json"
        if path.exists():
            manifest = json.loads(path.read_text())
            if (manifest["seed"] != SEED or manifest.get("symmetry") != "dihedral-16"
                    or manifest.get("previous") != str(root / "datasets/tsp-neural-direct/splits/splits.json")):
                raise ValueError("Split directory belongs to another experiment")
            verify_manifest(output, manifest)
        else:
            build(root, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/nfs1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lock_splits(args.root, args.output)
    print(f"Verified fresh holdouts and unchanged development sets in {args.output}", flush=True)


if __name__ == "__main__":
    main()
