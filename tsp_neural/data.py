"""Shared coordinate identities and training/evaluation file readers."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .tour_geometry import normalize, path_lengths, validate_tour, view


def instance_id(points):
    points = np.asarray(points, dtype="<f8")
    return hashlib.sha256(points[np.lexsort((points[:, 1], points[:, 0]))].tobytes()).hexdigest()[:20]


def split_key(points):
    # Catch duplicates after node permutations, translation, scaling and square symmetries.
    return min(instance_id(np.round(normalize(view(points, i)), 8)) for i in range(8))


def ttpl_cases(path, csv=False):
    with Path(path).open() as stream:
        for row in stream:
            if not row.strip():
                continue
            if csv:
                name, value, coords = row.translate(str.maketrans("", "", "[]'")).split(",", 2)
                yield name, np.fromstring(coords, sep=",").reshape(-1, 2), float(value)
            else:
                coords, route = row.split("output", 1)
                points = np.fromstring(coords, sep=" ").reshape(-1, 2)
                tour = np.fromstring(route, sep=" ", dtype=np.int64) - 1
                if len(tour) == len(points) + 1 and tour[0] == tour[-1]:
                    tour = tour[:-1]
                yield instance_id(points), points, path_lengths(points[validate_tour(tour, len(points))], closed=True)


def excluded_keys(paths):
    keys = set()
    for path in paths:
        if path.suffix == ".tsp":
            points = read_tsp(path)
            keys.add(split_key(points))
        elif path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as data:
                keys.update(split_key(points) for points in data["coords"])
        else:
            with path.open() as stream:
                csv = "output" not in stream.readline()
            keys.update(split_key(points) for _, points, _ in ttpl_cases(path, csv))
    return keys


def read_tsp(path):
    # The course's submission files are TSPLIB EUC_2D with 1-based node IDs.
    header, section, data = path.read_text().partition("NODE_COORD_SECTION")
    fields = dict(tuple(part.strip() for part in line.split(":", 1))
                  for line in header.splitlines() if ":" in line)
    if not section or fields.get("TYPE") != "TSP" or fields.get("EDGE_WEIGHT_TYPE") != "EUC_2D":
        raise ValueError(f"{path}: expected an EUC_2D TSP")
    points = {}
    for line in data.splitlines():
        if line.strip() == "EOF":
            break
        if line.strip():
            index, x, y = line.split()
            index = int(index)
            if index in points:
                raise ValueError(f"{path}: duplicate city {index}")
            points[index] = (float(x), float(y))
    count = int(fields["DIMENSION"])
    if points.keys() != set(range(1, count + 1)):
        raise ValueError(f"{path}: missing or unexpected city IDs")
    return np.asarray([points[i] for i in range(1, count + 1)])


def write_json(path, data):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def save_arrays(path, **arrays):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)
