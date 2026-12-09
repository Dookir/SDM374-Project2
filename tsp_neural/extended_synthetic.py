"""Freeze new thousand-city geometries and offline LKH3 references."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np

from . import next_gate_eval
from .construction_data import sha256
from .data import instance_id, save_arrays, write_json
from .direct_metrics import Cohort
from .direct_splits import orbit_key
from .solver import normalize, path_lengths


COORDINATE_SEED = 3742032
REFERENCE_OFFSET = 10_000
FAMILIES = ("anisotropic-strip", "jittered-grid", "uneven-lobes", "sparse-satellites")
FAMILY_DESCRIPTIONS = {
    "anisotropic-strip": "Long narrow strip with irregular orientation and thickness",
    "jittered-grid": "Rectangular lattice with subcell coordinate jitter",
    "uneven-lobes": "Three separated ellipses with unequal sizes, orientations, and city counts",
    "sparse-satellites": "Dense circular core surrounded by sparse cities in an outer annulus",
}


def _rotate(points, angle):
    cos, sin = np.cos(angle), np.sin(angle)
    return points @ np.array(((cos, sin), (-sin, cos)))


def _disk(rng, count, radius_min=0., radius_max=1.):
    angle = rng.uniform(0, 2 * np.pi, count)
    radius = np.sqrt(rng.uniform(radius_min ** 2, radius_max ** 2, count))
    return radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))


def stress_points(rng, count, family):
    """Generate a case without sharing a coordinate generator with earlier cohorts."""
    if family == "anisotropic-strip":
        width = rng.uniform(.015, .08)
        points = rng.uniform(-.5, .5, (count, 2)) * np.array((1., width))
    elif family == "jittered-grid":
        width = int(np.ceil(np.sqrt(count * rng.uniform(1., 1.8))))
        height = int(np.ceil(count / width))
        grid = np.column_stack((np.tile(np.arange(width), height), np.repeat(np.arange(height), width)))
        points = grid[rng.permutation(len(grid))[:count]] + rng.uniform(-.24, .24, (count, 2))
    elif family == "uneven-lobes":
        large, medium = rng.uniform(.60, .74), rng.uniform(.15, .21)
        sizes = rng.multinomial(count, (large, medium, 1 - large - medium))
        angles = 2 * np.pi * np.arange(3) / 3 + rng.uniform(-.15, .15, 3)
        centers = np.column_stack((np.cos(angles), np.sin(angles))) * rng.uniform(.75, 1.2, (3, 1))
        axes = np.array(((.40, .16), (.25, .16), (.15, .11))) * rng.uniform(.85, 1.15, (3, 2))
        points = np.concatenate([
            _rotate(_disk(rng, int(size)) * axis, rng.uniform(0, 2 * np.pi)) + center
            for size, axis, center in zip(sizes, axes, centers)
        ])
    elif family == "sparse-satellites":
        satellites = max(1, int(count * rng.uniform(.025, .065)))
        core = _disk(rng, count - satellites, radius_max=rng.uniform(.13, .28))
        outer = _disk(rng, satellites, radius_min=.50, radius_max=rng.uniform(.85, 1.10))
        points = np.concatenate((core, outer))
    else:
        raise ValueError(f"Unknown stress family: {family}")
    # A random city order avoids fixing city 0 to a particular lobe or grid edge.
    points = _rotate(points, rng.uniform(0, 2 * np.pi))
    return normalize(points[rng.permutation(count)])


def _load_frozen(folder, manifest, settings):
    archive = folder / "cohort.npz"
    if manifest["settings"] != settings or sha256(archive) != manifest["sha256"]:
        raise ValueError("Synthetic stress cohort settings or frozen data changed")
    with np.load(archive, allow_pickle=False) as data:
        points, refs, tours = data["points"], data["references"], data["tours"]
        ids, families = data["ids"].tolist(), data["families"].tolist()
    count = sum(settings["cases"].values())
    cities = settings["cities"]
    if (points.shape != (count, cities, 2) or tours.shape != (count, cities) or refs.shape != (count,)
            or len(set(ids)) != count or Counter(families) != settings["cases"]
            or not np.isfinite(points).all() or not np.isfinite(refs).all() or (refs <= 0).any()
            or not (np.sort(tours, axis=1) == np.arange(cities)).all()):
        raise ValueError("Malformed synthetic stress cohort")
    lengths = path_lengths(points[np.arange(count)[:, None], tours], closed=True)
    if not np.allclose(lengths, refs, atol=1e-12, rtol=0):
        raise ValueError("Frozen references do not match the saved tours")
    return Cohort(ids, points, refs, families, "euclidean")


def prepare_synthetic(root: Path, output: Path, *, workers=8, smoke=False) -> Cohort:
    """Prepare four stress families and record graph identities before inference."""
    if workers < 1:
        raise ValueError("At least one reference worker is required")
    folder = output / "synthetic-stress"
    folder.mkdir(parents=True, exist_ok=True)
    executable = root / "code/vendor/LKH3/LKH"
    previous = root / "datasets/tsp-neural-closing/splits/splits.json"
    gate_cohorts = root / "outputs/tsp-neural-gate-next/cohorts"
    prior = [previous, gate_cohorts / "splits.json", gate_cohorts / "validation.npz", gate_cohorts / "blind.npz"]
    settings = dict(
        smoke=smoke, cities=64 if smoke else 1000, coordinate_seed=COORDINATE_SEED,
        cases=dict.fromkeys(FAMILIES, 1 if smoke else 32), families=FAMILY_DESCRIPTIONS,
        generator_sha256=sha256(Path(__file__)), metric="euclidean", lkh_sha256=sha256(executable),
        reference="Shortest valid LKH3 tour across two seeds, with bounded 3-opt retry if neither returned a tour",
        reference_code_sha256=sha256(Path(next_gate_eval.__file__)),
        reference_first_seed=next_gate_eval.REFERENCE_SEED + 2 * REFERENCE_OFFSET,
        reference_time_limit_seconds=next_gate_eval.REFERENCE_TIME,
        reference_wall_timeout_seconds=next_gate_eval.REFERENCE_WALL_TIMEOUT,
        previous_manifests={str(path.relative_to(root)): sha256(path) for path in prior} if not smoke else {},
    )
    path = folder / "manifest.json"
    if path.exists():
        return _load_frozen(folder, json.loads(path.read_text()), settings)

    seen, prior_graphs = set(), 0
    if not smoke:
        seen, prior_graphs = next_gate_eval.excluded_orbits(root, previous)
        gate_manifest = json.loads((gate_cohorts / "splits.json").read_text())
        for split in ("validation", "blind"):
            archive = gate_cohorts / f"{split}.npz"
            if gate_manifest["splits"][split]["sha256"] != sha256(archive):
                raise ValueError(f"Prior gate coordinates changed for {split}")
            with np.load(archive, allow_pickle=False) as old:
                seen.update(orbit_key(points) for points in old["points"])
                prior_graphs += len(old["points"])
    excluded_orbits = len(seen)

    rng = np.random.default_rng(COORDINATE_SEED)
    points, ids, orbits, families = [], [], [], []
    for family, count in settings["cases"].items():
        for _ in range(count):
            coords = stress_points(rng, settings["cities"], family)
            orbit = orbit_key(coords)
            if orbit in seen:
                raise ValueError(f"Stress instance in {family} overlaps a previous graph")
            seen.add(orbit)
            points.append(coords)
            ids.append(instance_id(coords))
            orbits.append(orbit)
            families.append(family)

    assignments = [dict(id=key, orbit=orbit, family=family) for key, orbit, family in zip(ids, orbits, families)]
    next_gate_eval.lock_json(folder / "coordinates.json", dict(settings=settings, instances=assignments))
    scratch = folder / "reference-scratch"
    scratch.mkdir(exist_ok=True)
    label = partial(next_gate_eval.label_reference, executable.resolve(), scratch)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        references = []
        for result in pool.map(label, enumerate(points, REFERENCE_OFFSET)):
            references.append(result)
            if len(references) % 32 == 0:
                print(f"synthetic-stress references: {len(references)}/{len(points)}", flush=True)
    tours, lengths, statuses = zip(*references)
    archive = folder / "cohort.npz"
    save_arrays(archive, points=np.stack(points), ids=np.asarray(ids), orbits=np.asarray(orbits),
                families=np.asarray(families), references=np.asarray(lengths), tours=np.stack(tours))
    manifest = dict(settings=settings, sha256=sha256(archive), prior_graphs=prior_graphs,
                    excluded_orbits=excluded_orbits, reference_statuses=dict(Counter(s for row in statuses for s in row)),
                    instances=[dict(case, reference=float(length), reference_status=list(status))
                               for case, length, status in zip(assignments, lengths, statuses)])
    write_json(path, manifest)
    return _load_frozen(folder, manifest, settings)
