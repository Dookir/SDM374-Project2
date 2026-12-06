"""Freeze the third thousand-city holdout after excluding both previous rounds."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path

import numpy as np

from .construction_data import FAMILIES, format_case, invit_cases, iridia_cases, sha256
from .data import instance_id, split_key, write_json
from .direct_splits import DEV, HOLDOUT, add_coordinates, atomic_bytes, orbit_key, verify_manifest


SEED = 3742028
EXPECTED = {"dev-uniform": {"uniform": 64}, "dev-invit": dict.fromkeys(FAMILIES, 16),
            "holdout-iridia": {"uniform": 200}, "holdout-invit": dict.fromkeys(FAMILIES, 30)}


def _verify_counts(manifest):
    if set(manifest["splits"]) != set(EXPECTED):
        raise ValueError("Unexpected closing split groups")
    ids = set()
    for name, expected in EXPECTED.items():
        rows = manifest["splits"][name]["instances"]
        if Counter(row["family"] for row in rows) != expected:
            raise ValueError(f"Wrong number of instances in {name}")
        keys = {row["id"] for row in rows}
        if len(keys) != len(rows) or ids & keys:
            raise ValueError(f"Overlapping instance IDs in {name}")
        ids.update(keys)


def _sample(pool, count, seen, rng):
    """Exclude graph symmetries and record the actual eligible pool before sampling."""
    free = []
    for row in pool:
        orbit = orbit_key(row.points)
        if orbit not in seen:
            seen.add(orbit)
            free.append((row, orbit))
    if len(free) < count:
        raise ValueError(f"Need {count} fresh instances, found only {len(free)}")
    return [free[index] for index in rng.permutation(len(free))[:count]], len(free)


def _build(root, output, prior_file):
    data = root / "datasets"
    iridia, invit = data / "iridia-rue", data / "invit-msvdrp"
    prior = json.loads(prior_file.read_text())
    verify_manifest(prior_file.parent, prior)
    sources = dict(prior["source_sha256"])
    paths = [Path(path) for path in sources]
    coord_paths = {p for p in paths if p.suffix in (".tsp", ".npz") or
                   (p.suffix == ".txt" and p.name != "optimum-and-bestknown-RUE.txt")}
    published_uniform = set()
    for name in ("validation200", "validation-new100"):
        manifest = iridia / name / "manifest.json"
        published_uniform.update(row["name"] for row in json.loads(manifest.read_text())["instances"])
    old = json.loads((invit / "tsp1000-holdout200/manifest.json").read_text())
    published_invit = {(row["distribution"], str(row["published_row_1based"])) for row in old["instances"]}
    # Include the provisional second-round manifest as well as its final replacement.
    prior_paths = [Path(prior["previous"]), prior_file]
    provisional = prior_file.parent.parent / "splits/splits.json"
    if provisional.exists():
        prior_paths.append(provisional)
    for path in prior_paths:
        old = json.loads(path.read_text())["splits"]
        sources[str(path)] = sha256(path)
        for name, group in old.items():
            cohort = path.parent / f"{name}.txt"
            sources[str(cohort)] = group["sha256"]
            coord_paths.add(cohort)
            if name == "holdout-iridia":
                published_uniform.update(row["name"] for row in group["instances"])
            if name in ("dev-invit", "holdout-invit"):
                published_invit.update((row["family"], str(row["name"])) for row in group["instances"])
    seen = set()
    known_graphs = add_coordinates(sorted(coord_paths), seen)
    from neural_tsp.data import synthetic
    for seed in sorted({int(p.stem) for p in paths if p.suffix == ".pt"}):
        for distribution in range(4):
            seen.add(orbit_key(synthetic(seed, 1000, distribution)))
    excluded = len(seen)
    rng = np.random.default_rng(SEED)
    pool = [r for r in iridia_cases(iridia) if r.name not in published_uniform]
    uniforms, uniform_count = _sample(pool, 200, seen, rng)
    eligible = {"uniform": uniform_count}
    groups = invit_cases(invit)
    nonuniforms = []
    for family in FAMILIES:
        pool = [r for r in groups[family] if (family, r.name) not in published_invit]
        chosen, eligible[family] = _sample(pool, 30, seen, rng)
        nonuniforms.extend(chosen)
    splits = {name: prior["splits"][name] for name in DEV}
    for name in DEV:
        atomic_bytes(output / f"{name}.txt", (prior_file.parent / f"{name}.txt").read_bytes())
    for name, pairs in zip(HOLDOUT, (uniforms, nonuniforms)):
        out = output / f"{name}.txt"
        atomic_bytes(out, "".join(format_case(r, csv=name == "holdout-iridia") for r, _ in pairs).encode())
        splits[name] = {"sha256": sha256(out), "instances": [
            {"name": row.name, "family": row.family, "id": instance_id(row.points), "reference": row.reference,
             "split_key": split_key(row.points), "orbit_key": orbit} for row, orbit in pairs
        ]}
    manifest = {"seed": SEED, "symmetry": "dihedral-16", "previous": str(prior_file), "splits": splits,
                "source_sha256": sources, "known_raw_thousand_city_graphs": known_graphs,
                "excluded_coordinate_keys": excluded, "eligible_before_sampling": eligible}
    _verify_counts(manifest)
    verify_manifest(output, manifest)
    write_json(output / "splits.json", manifest)


def lock_splits(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    previous = root / "datasets/tsp-neural-direct-next/splits-v2/splits.json"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".split.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        target = output / "splits.json"
        if target.exists():
            manifest = json.loads(target.read_text())
            if (manifest["seed"] != SEED or manifest["symmetry"] != "dihedral-16"
                    or manifest["previous"] != str(previous)):
                raise ValueError("Existing directory belongs to a different split")
            _verify_counts(manifest)
            verify_manifest(output, manifest)
        else:
            _build(root, output, previous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/nfs1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lock_splits(args.root, args.output)
    print(f"Verified 64+64 development graphs and 200+120 fresh holdout graphs in {args.output}")
