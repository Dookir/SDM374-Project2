"""Lock Project 2 evaluation splits and revise training labels offline."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from typing import NamedTuple, Optional
import zipfile

import numpy as np

from .data import excluded_keys, instance_id, save_arrays, split_key, ttpl_cases, write_json
from .solver import path_lengths, validate_tour


SEED = 3742026
FAMILIES = ("clustered1", "clustered2", "explosion", "implosion")


class Case(NamedTuple):
    points: np.ndarray
    reference: float
    name: str
    family: str
    tour: Optional[np.ndarray] = None


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iridia_cases(folder):
    references = {}
    with (folder / "optimum-and-bestknown-RUE.txt").open() as stream:
        for line in stream:
            parts = line.strip().split(" - ")
            if len(parts) == 3 and parts[0].startswith("1000-") and parts[1] == "optimum":
                references[parts[0]] = int(parts[2])
    rows = []
    with tarfile.open(folder / "RUE.Instances.1000.tar.bz2", "r|bz2") as archive:
        for item in archive:
            if not item.isfile():
                continue
            name = Path(item.name).stem
            if name not in references:
                continue
            text = archive.extractfile(item).read().decode("ascii")
            fields = text.partition("NODE_COORD_SECTION")[2].partition("EOF")[0]
            raw = np.fromstring(fields, sep=" ", dtype=np.int64).reshape(-1, 3)
            raw = raw[np.argsort(raw[:, 0])]
            if not np.array_equal(raw[:, 0], np.arange(1, 1001)):
                raise ValueError(f"{name}: missing or repeated city IDs")
            rows.append(Case(raw[:, 1:] / 1e6, references[name] / 1e6, name, "uniform"))
    if len(rows) != 1000 or len(references) != 1000:
        raise ValueError("Expected 1,000 distinct IRIDIA instances with proven optima")
    return sorted(rows, key=lambda row: int(row.name.split("-")[1]))


def invit_cases(folder):
    groups = {}
    with zipfile.ZipFile(folder / "INViT_data.zip") as archive:
        for family in FAMILIES:
            coords = f"data/data_farm/tsp/tsp1000/tsp1000_{family}.txt"
            tours = f"data/solution_farm/tsp1000_{family}/LKH3_runs10.txt"
            rows = []
            with archive.open(coords) as points_file, archive.open(tours) as tours_file:
                for index, (x, y) in enumerate(zip(points_file, tours_file), 1):
                    points = np.fromstring(x.decode().replace(",", " "), sep=" ").reshape(1000, 2)
                    tokens = y.decode().split()
                    tour = validate_tour(np.fromstring(tokens[0], sep=",", dtype=np.int64), 1000)
                    reference = path_lengths(points[tour], closed=True)
                    if not np.isclose(reference, float(tokens[1]), rtol=1e-6, atol=0):
                        raise ValueError(f"{family}/{index}: supplied tour and objective disagree")
                    rows.append(Case(points, float(reference), str(index), family, tour))
            if len(rows) != 200:
                raise ValueError(f"{family}: expected 200 instances")
            groups[family] = rows
    return groups


def sample_lock(pool, size, seen, rng):
    rows = []
    for position in rng.permutation(len(pool)):
        row = pool[position]
        key = split_key(row.points)
        if key in seen:
            continue
        seen.add(key)
        rows.append(row)
        if len(rows) == size:
            return rows
    raise ValueError(f"Found only {len(rows)} of {size} distinct eligible instances")


def format_case(row, csv):
    if csv:
        points = ",".join(format(value, ".17g") for value in row.points.flatten())
        return f"{row.name},{row.reference:.17g},{points}\n"
    points = " ".join(format(value, ".17g") for value in row.points.flatten())
    cities = row.tour + 1
    order = " ".join(map(str, np.r_[cities, cities[0]]))
    return f"{points} output {order}\n"


def lock_splits(root, output):
    manifest = output / "splits.json"
    if manifest.exists():
        locked = json.loads(manifest.read_text())
        for name, info in locked["splits"].items():
            if sha256(output / f"{name}.txt") != info["sha256"]:
                raise ValueError(f"The locked split was modified: {name}")
        for path, checksum in locked["source_sha256"].items():
            if sha256(Path(path)) != checksum:
                raise ValueError(f"A source used by the locked splits was modified: {path}")
        return

    data = root / "datasets"
    ttpl = data / "ttpl/data/TSP"
    iridia = data / "iridia-rue"
    invit = data / "invit-msvdrp"
    known_training = data / "tsp-neural-v2/teachers.npz"
    dev = ttpl / "val/validation_TSP1000_n128.txt"
    exclusions = [
        known_training, ttpl / "test/MCTS_tsp1000_test_concorde.txt",
        data / "maskco/tsp1000_concorde_23.11812.npz",
        iridia / "validation200/instances.txt", iridia / "validation-new100/instances.txt",
        invit / "tsp1000-holdout200/instances.txt",
    ]
    sources = [*exclusions, dev, iridia / "RUE.Instances.1000.tar.bz2",
               iridia / "optimum-and-bestknown-RUE.txt", invit / "INViT_data.zip"]
    seen = excluded_keys(exclusions)
    with dev.open() as stream:
        raw_lines = [line.strip() for line in stream if line.strip()]
    dev_rows = list(ttpl_cases(dev))
    if len(raw_lines) != len(dev_rows) or len(raw_lines) < 64:
        raise ValueError("The TTPL development file has insufficient instances")
    rng = np.random.default_rng(SEED)
    # Exclude the entire TTPL development source from both new test sets.
    dev_keys = {split_key(points) for _, points, _ in dev_rows}
    holdout_seen = seen | dev_keys

    groups = invit_cases(invit)
    held_iridia = sample_lock(iridia_cases(iridia), 200, holdout_seen, rng)
    held_invit = [row for family in FAMILIES for row in sample_lock(groups[family], 50, holdout_seen, rng)]
    dev_invit = [row for family in FAMILIES for row in sample_lock(groups[family], 16, holdout_seen, rng)]
    dev_meta, dev_lines = [], []
    for position in rng.permutation(len(dev_rows)):
        name, points, reference = dev_rows[position]
        key = split_key(points)
        if key in seen:
            continue
        seen.add(key)
        dev_meta.append({"name": name, "family": "uniform", "id": instance_id(points),
                         "split_key": key, "source_row": int(position + 1), "reference": float(reference)})
        dev_lines.append(raw_lines[position] + "\n")
        if len(dev_meta) == 64:
            break
    if len(dev_meta) != 64:
        raise ValueError("Fewer than 64 distinct TTPL development instances")

    splits = {}
    for name, rows in (("holdout-iridia", held_iridia), ("holdout-invit", held_invit),
                       ("dev-invit", dev_invit)):
        csv = name == "holdout-iridia"
        path = output / f"{name}.txt"
        path.write_text("".join(format_case(row, csv) for row in rows))
        splits[name] = {"sha256": sha256(path), "instances": [
            {"name": row.name, "family": row.family, "id": instance_id(row.points),
             "split_key": split_key(row.points), "reference": row.reference}
            for row in rows
        ]}
    path = output / "dev-uniform.txt"
    path.write_text("".join(dev_lines))
    splits["dev-uniform"] = {"sha256": sha256(path), "instances": dev_meta}
    keys = [row["split_key"] for info in splits.values() for row in info["instances"]]
    if len(keys) != len(set(keys)):
        raise ValueError("Locked splits overlap after coordinate normalization")
    write_json(manifest, {"seed": SEED, "source_sha256": {str(path): sha256(path) for path in sources},
                          "splits": splits})
    print("Locked 64 uniform and 64 nonuniform dev instances, 200 IRIDIA and 200 INViT holdout instances",
          flush=True)


def load_training(path):
    with np.load(path, allow_pickle=False) as data:
        coords, tours = data["coords"], data["tours"]
    if coords.shape != (20000, 1000, 2) or tours.shape != coords.shape[:2]:
        raise ValueError("Expected the previous 16,000 uniform and 4,000 nonuniform training graphs")
    return coords, tours


def validate_source(root, dataset, split_file):
    old = root / "datasets/tsp-neural-v2/teachers.npz"
    locked = json.loads(split_file.read_text())
    if locked["source_sha256"].get(str(old)) != sha256(old):
        raise ValueError("The prior training pool differs from the split exclusions")
    with np.load(old, allow_pickle=False) as data:
        shifted = data["shifted"]
        pool = data["coords"]
        expected = np.r_[np.flatnonzero(~shifted)[:16000], np.flatnonzero(shifted)]
    coords, _ = load_training(dataset)
    if not np.array_equal(coords, pool[expected]):
        raise ValueError("Training instance order or coordinates differ from the audited pool")


def lock_job(folder, config):
    path = folder / "job.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError(f"Settings changed for existing output: {folder}")
    write_json(path, config)


def lkh_attempt(lkh, points, seed):
    timed_out = False

    def deadline():
        nonlocal timed_out
        timed_out = True

    try:
        route = lkh.run(points, 3, seed, quality=True, candidate_type="POPMUSIC", subgradient=False,
                        allow_fallback=False, on_timeout=deadline)
        return route, "timeout_with_tour" if timed_out else "completed"
    except subprocess.TimeoutExpired:
        return None, "timeout"
    except (OSError, RuntimeError, ValueError):
        return None, "error"


def lkh_row(lkh, coords, index):
    routes, statuses = [], []
    for repetition in range(2):
        route, status = lkh_attempt(lkh, coords[index], SEED + index * 2 + repetition)
        routes.append(route if route is not None else np.full(1000, -1))
        statuses.append(status)
    return routes, statuses


def label(args):
    coords, _ = load_training(args.data)
    count = args.limit
    if not 1 <= count <= 4000:
        raise ValueError("Expected 1 to 4,000 nonuniform teacher graphs")
    config = {"data_sha256": sha256(args.data), "teacher": args.command, "count": count,
              "instances_per_part": args.batch}
    if args.command == "lkh":
        config.update(lkh_sha256=sha256(args.lkh), seed=SEED, seconds=3, runs=2,
                      candidate_set="POPMUSIC", subgradient=False)
    else:
        config.update(checkpoint_sha256=sha256(args.checkpoint), decode_nodes=args.decode_nodes,
                      amp=args.amp, views=8)
    lock_job(args.output, config)

    if args.command == "lkh":
        from neural_tsp.search import LKH

        lkh = LKH(args.lkh, args.scratch)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for start in range(0, count, args.batch):
                path = args.output / f"{start:04d}.npz"
                if path.exists():
                    continue
                indices = np.arange(16000 + start, min(16000 + count, 16000 + start + args.batch))
                rows = list(pool.map(partial(lkh_row, lkh, coords), indices))
                tours, statuses = zip(*rows)
                save_arrays(path, indices=indices, tours=np.asarray(tours, dtype=np.int16),
                            statuses=np.asarray(statuses))
                if start % (args.batch * 4) == 0 or indices[-1] == 15999 + count:
                    print(f"LKH {indices[-1] - 15999}/{count}", flush=True)
    else:
        from .construction import load_construction

        solver = load_construction(args.checkpoint, args.device, amp=args.amp, decode_nodes=args.decode_nodes)
        for start in range(0, count, args.batch):
            path = args.output / f"{start:04d}.npz"
            if path.exists():
                continue
            indices = np.arange(16000 + start, min(16000 + count, 16000 + start + args.batch))
            tours = [tour for tour, _ in solver.solve_many(coords[indices])]
            save_arrays(path, indices=indices, tours=np.asarray(tours, dtype=np.int16))
            if start % (args.batch * 4) == 0 or indices[-1] == 15999 + count:
                print(f"SIL eight-view {indices[-1] - 15999}/{count}", flush=True)


def parts(folder, teacher, data_sha):
    config = json.loads((folder / "job.json").read_text())
    if config["teacher"] != teacher or config["data_sha256"] != data_sha or config["count"] != 4000:
        raise ValueError(f"Unexpected teacher inputs at {folder}")
    tours, statuses, indices = [], [], []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            indices.extend(data["indices"])
            tours.extend(data["tours"])
            if teacher == "lkh":
                statuses.extend(data["statuses"])
    if indices != list(range(16000, 20000)):
        raise ValueError(f"Teacher has an incomplete or inconsistent row range: {folder}")
    return tours, statuses


def revise_labels(args):
    coords, labels = load_training(args.data)
    data_sha = sha256(args.data)
    lkh, statuses = parts(args.lkh, "lkh", data_sha)
    sil, _ = parts(args.sil, "sil", data_sha)
    result = labels.copy()
    rows = []
    for position, index in enumerate(range(16000, 20000)):
        names = ("original", "sil", "lkh_seed_1", "lkh_seed_2")
        candidates = (labels[index], sil[position], *lkh[position])
        lengths = {}
        for name, tour in zip(names, candidates):
            if tour[0] >= 0:
                lengths[name] = float(path_lengths(coords[index, validate_tour(tour, 1000)], closed=True))
        source = min(lengths, key=lengths.get)
        result[index] = candidates[names.index(source)]
        rows.append({"id": instance_id(coords[index]), "index": index, "selected": source,
                     "lengths": lengths, "improvement": lengths["original"] - lengths[source],
                     "lkh_statuses": statuses[position].tolist()})
    target = args.output / "revised.npz"
    save_arrays(target, coords=coords, tours=result)
    chosen = Counter(row["selected"] for row in rows)
    outcomes = Counter(status for row in rows for status in row["lkh_statuses"])
    original = sum(row["lengths"]["original"] for row in rows)
    summary = {"sources": dict(chosen), "lkh_outcomes": dict(outcomes),
               "improved_instances": sum(row["improvement"] > 0 for row in rows),
               "relative_total_reduction_percent": 100 * sum(row["improvement"] for row in rows) / original}
    write_json(args.output / "label_audit.json", {"original_sha256": data_sha, "revised_sha256": sha256(target),
                                                 "lkh": json.loads((args.lkh / "job.json").read_text()),
                                                 "sil": json.loads((args.sil / "job.json").read_text()),
                                                 "summary": summary, "instances": rows})
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("split", help="Freeze dev and test instances before training")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    for name in ("sil", "lkh"):
        p = sub.add_parser(name, help=f"Collect offline {name} training tours")
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--batch", type=int, default=32)
        p.add_argument("--limit", type=int, default=4000)
        if name == "sil":
            p.add_argument("--checkpoint", type=Path, required=True)
            p.add_argument("--device", default="cuda")
            p.add_argument("--amp", action="store_true")
            p.add_argument("--decode-nodes", type=int, default=12000)
        else:
            p.add_argument("--lkh", type=Path, required=True)
            p.add_argument("--scratch", type=Path, required=True)
            p.add_argument("--workers", type=int, default=6)
    p = sub.add_parser("revise")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--lkh", type=Path, required=True)
    p.add_argument("--sil", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "split":
        lock_splits(args.root, args.output)
        validate_source(args.root, args.root / "datasets/tsp-neural-v2/supervised.npz",
                        args.output / "splits.json")
    elif args.command == "revise":
        revise_labels(args)
    else:
        if args.batch < 1:
            parser.error("--batch must be positive")
        if args.command == "sil":
            import torch

            torch.set_num_threads(2)
        label(args)


if __name__ == "__main__":
    main()
