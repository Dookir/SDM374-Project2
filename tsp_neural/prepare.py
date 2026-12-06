"""Build disjoint teacher-route datasets. Classic solvers run only in this module."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import subprocess
import tarfile
import zipfile

import numpy as np

from .data import excluded_keys, save_arrays, split_key, write_json
from .solver import normalize, path_lengths, validate_tour


def shortest(points, teachers):
    routes = [validate_tour(np.asarray(tour, dtype=np.int64), len(points)) for tour in teachers]
    return min(routes, key=lambda tour: path_lengths(points[tour], closed=True))


def npy_prefix(archive, key, count):
    # A prefix avoids expanding the 1.28M-instance public archive into RAM.
    with archive.open(key + ".npy") as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f"Unsupported NumPy version: {version}")
        if fortran or dtype.hasobject or not shape:
            raise ValueError(f"Expected a C-contiguous numeric array for {key}")
        records = min(shape[0], count)
        size = int(np.prod(shape[1:])) * records
        return np.frombuffer(stream.read(size * dtype.itemsize), dtype=dtype).reshape((records, *shape[1:]))


def public_rows(path, count):
    with zipfile.ZipFile(path) as archive:
        keys = {Path(name).stem for name in archive.namelist()}
        coord_key = next(iter(keys & {"coords", "points", "coordinates", "problems"}), None)
        tour_key = next(iter(keys & {"opt_tours", "tour", "tours", "solutions", "routes"}), None)
        if not coord_key or not tour_key:
            raise ValueError(f"Expected coordinates and tours in {path}, found {sorted(keys)}")
        coords = npy_prefix(archive, coord_key, count)
        tours = npy_prefix(archive, tour_key, count)
        if len(coords) != len(tours):
            raise ValueError("Public coordinates and routes have different counts")
        for points, tour in zip(coords, tours):
            tour = np.asarray(tour, dtype=np.int64)
            if tour.size == len(points) + 1 and tour[0] == tour[-1]:
                tour = tour[:-1]
            if tour.min() == 1 and tour.max() == len(points):
                tour -= 1
            yield points.astype(np.float64), validate_tour(tour, len(points))


def historical_rows(paths):
    for path in paths:
        if path.is_dir():
            members = (p.read_bytes() for p in sorted(path.glob("train-*.npz")))
            yield from historical_members(members)
        else:
            with tarfile.open(path) as archive:
                members = (archive.extractfile(item).read() for item in archive
                           if "/data/static/train-" in item.name and item.name.endswith(".npz"))
                yield from historical_members(members)


def historical_members(members):
    for blob in members:
        with np.load(io.BytesIO(blob), allow_pickle=False) as data:
            points = data["points"]
            if len(points) == 1000 and int(data["distribution"]) in (1, 2, 3):
                yield points, shortest(points, data["teachers"])


def synthetic(seed):
    rng = np.random.default_rng(seed)
    points = rng.random((1000, 2))
    family = seed % 4
    if family == 0:
        centers = rng.random((8, 2))
        spread = rng.uniform(0.025, 0.08)
        points = centers[rng.integers(8, size=len(points))] + rng.normal(0, spread, points.shape)
    elif family == 1:
        points[:, 0] **= rng.uniform(1.8, 4.0)
    elif family == 2:
        points[:, 1] *= rng.uniform(.12, .45)
    else:
        distances = rng.uniform(.05, 1, size=(len(points), 1)) ** 2
        points = 0.5 + (points - 0.5) * distances
    return normalize(points)


def prepare_public(args):
    seen = excluded_keys(args.exclude)
    uniform, shifted = [], []

    def add(rows, target, maximum):
        for points, tour in rows:
            if len(target) >= maximum:
                break
            if len(points) != 1000:
                continue
            key = split_key(points)
            if key in seen:
                continue
            seen.add(key)
            target.append((points, tour))

    if args.uniform:
        reserve = args.uniform + max(200, args.uniform // 10)
        if args.public is None:
            raise ValueError("Uniform public data is required")
        add(public_rows(args.public, reserve), uniform, args.uniform)
        if len(uniform) != args.uniform:
            raise ValueError(f"Expected {args.uniform} public records, got {len(uniform)}")
    add(historical_rows(args.old), shifted, args.shifted)
    for path in args.extra:
        add(public_rows(path, args.shifted * 2), shifted, args.shifted)
    if len(shifted) < args.shifted:
        from neural_tsp.search import LKH

        lkh = LKH(args.lkh, args.scratch)

        def label(seed):
            points = synthetic(seed)
            for duration in (args.seconds, args.seconds * 2):
                try:
                    return points, lkh.run(points, duration, seed, quality=True)
                except (subprocess.TimeoutExpired, RuntimeError):
                    pass
            return None

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            start = args.seed
            while len(shifted) < args.shifted:
                stop = start + min(128, args.shifted - len(shifted))
                add((row for row in pool.map(label, range(start, stop)) if row), shifted, args.shifted)
                if stop - args.seed > args.shifted * 2:
                    raise RuntimeError("Teacher repeatedly failed to label synthetic instances")
                start = stop
                print(f"Shifted training routes: {len(shifted)}/{args.shifted}", flush=True)
    rows = uniform + shifted
    if not rows:
        raise ValueError("No training routes were collected")
    coords, tours = zip(*rows)
    save_arrays(args.output, coords=np.stack(coords), tours=np.asarray(tours, dtype=np.int16),
                shifted=np.arange(len(rows)) >= len(uniform))


def subset(args):
    rows = list(public_rows(args.public, args.count))
    coords, tours = zip(*rows)
    save_arrays(args.output, coords=np.asarray(coords), tours=np.asarray(tours, dtype=np.int16))


def partition(args):
    with np.load(args.data, allow_pickle=False) as data:
        coords, tours, shifted = data["coords"], data["tours"], data["shifted"]
    uniform_ids = np.flatnonzero(~shifted)
    if len(uniform_ids) != args.uniform + args.mine + args.gains:
        raise ValueError("Counts do not match the uniform teacher pool")
    for name, indices in (
        ("supervised", np.r_[uniform_ids[:args.uniform], np.flatnonzero(shifted)]),
        ("mine", uniform_ids[args.uniform:args.uniform + args.mine]),
        ("gains", uniform_ids[args.uniform + args.mine:]),
    ):
        save_arrays(args.output / (name + ".npz"), coords=coords[indices], tours=tours[indices])


def training_sample(args):
    with np.load(args.data, allow_pickle=False) as data:
        coords, tours = data["coords"], data["tours"]
    if not 0 < args.uniform < len(coords) or not 0 < args.count <= len(coords):
        raise ValueError("Invalid sample or uniform training count")
    rng = np.random.default_rng(args.seed)
    count_uniform = round(args.count * args.uniform / len(coords))
    selected = np.sort(np.r_[
        rng.choice(args.uniform, size=count_uniform, replace=False),
        args.uniform + rng.choice(len(coords) - args.uniform, size=args.count - count_uniform, replace=False)
    ])
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("w") as stream:
        for index in selected:
            points = " ".join(format(x, ".17g") for x in coords[index].flat)
            cities = tours[index].astype(np.int64) + 1
            # TTPL's reader discards the repeated start city at the end.
            tour = " ".join(map(str, np.r_[cities, cities[0]]))
            stream.write(f"{points} output {tour}\n")
    temporary.replace(args.output)
    write_json(args.output.with_suffix(".json"), {
        "split": "supervised training", "training_graphs": len(coords),
        "sampled_graphs": len(selected), "uniform": count_uniform,
        "nonuniform": len(selected) - count_uniform, "seed": args.seed,
        "source": str(args.data), "indices": selected.tolist(),
        "reference": "teacher route",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("subset")
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, required=True)
    p = sub.add_parser("partition")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--uniform", type=int, default=16000)
    p.add_argument("--mine", type=int, default=2000)
    p.add_argument("--gains", type=int, default=500)
    p = sub.add_parser("training-sample")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--uniform", type=int, default=16000)
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--seed", type=int, default=263740)
    p = sub.add_parser("teachers")
    p.add_argument("--public", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--old", type=Path, nargs="*", default=[])
    p.add_argument("--extra", type=Path, nargs="*", default=[])
    p.add_argument("--exclude", type=Path, nargs="+", required=True)
    p.add_argument("--uniform", type=int, default=16000)
    p.add_argument("--shifted", type=int, default=4000)
    p.add_argument("--lkh", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seconds", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=228000)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "subset":
        subset(args)
    elif args.command == "partition":
        args.output.mkdir(parents=True, exist_ok=True)
        partition(args)
    elif args.command == "training-sample":
        training_sample(args)
    else:
        prepare_public(args)


if __name__ == "__main__":
    main()
