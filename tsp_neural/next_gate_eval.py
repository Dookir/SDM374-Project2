"""Prepare fresh TSP cohorts, compare endpoint strategies, and test one frozen choice."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import partial
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import torch

from .closing_decode import ClosingSolver
from .closing_run import ClosingExperiment
from .construction_data import FAMILIES, load_training, sha256
from .data import instance_id, save_arrays, write_json
from .direct_decode import COURSE, SQUARE
from .direct_metrics import Cohort, benchmark, comparison, read_metrics
from .direct_splits import add_coordinates, orbit_key
from .ending import EndingModel
from .solver import normalize, path_lengths


FAMILY_ORDER = ("uniform", *FAMILIES)
SPLITS = {"validation": (3742029, (64, 16, 16, 16, 16)),
          "blind": (3742030, (128, 32, 32, 32, 32))}
REFERENCE_SEED = 3742031
REFERENCE_TIME = 3
REFERENCE_WALL_TIMEOUT = 12
COURSE_NATIVE = "course-native"
RIGHT = "a2-right"
LEARNED = "a2-learned"
MIXED = "a2-mixed"
LATE = "a2-learned-late"
RETRAINED = "a2-learned-retrained"
SIL = "sil-current"
LATENCY_TRIALS = 10
RESAMPLES = 4000


def synthetic(rng, count, family):
    """Independent synthetic families inspired by the MSVDRP distributions."""
    if family in ("clustered1", "clustered2"):
        centers, diversity = (3, 10) if family == "clustered1" else (7, 50)
        banks = rng.uniform(0, diversity, (centers, 2))
        points = banks[rng.integers(centers, size=count)] + rng.standard_normal((count, 2))
        return normalize(points)
    points = rng.random((count, 2))
    if family == "uniform":
        return points
    center = rng.random(2)
    radius = rng.uniform(.1, .5)
    vectors = points - center
    distances = np.linalg.norm(vectors, axis=1)
    affected = (distances > 0) & (distances < radius)
    if family == "explosion":
        outer_radius = radius + rng.exponential(.1, affected.sum())
        points[affected] = center + vectors[affected] * (outer_radius / distances[affected])[:, None]
    elif family == "implosion":
        scale = 1 / (1 + abs(rng.standard_normal()))
        points[affected] = center + scale * vectors[affected]
    else:
        raise ValueError(f"Unknown synthetic distribution: {family}")
    return normalize(points)


def excluded_orbits(root, previous):
    prior = json.loads(previous.read_text())
    paths = [Path(value) for value in prior["source_sha256"]]
    historical = root / "datasets/tsp-neural-direct/revised/revised.npz"
    coordinate_sources = {p for p in paths if p.suffix in (".tsp", ".npz") or
                          (p.suffix == ".txt" and p.name != "optimum-and-bestknown-RUE.txt")}
    coordinate_sources.update(previous.parent / f"{name}.txt" for name in prior["splits"])
    coordinate_sources.add(historical)
    seen = set()
    raw_count = add_coordinates(sorted(coordinate_sources), seen)
    from neural_tsp.data import synthetic as previous_synthetic

    for seed in sorted({int(p.stem) for p in paths if p.suffix == ".pt"}):
        for family in range(4):
            seen.add(orbit_key(previous_synthetic(seed, 1000, family)))
    return seen, raw_count


def lock_json(path, record):
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError(f"Different settings already recorded in {path}")
    else:
        write_json(path, record)


def reference_attempt(executable, scratch, points, seed, *, retry=False):
    from neural_tsp.search import read_lkh_tour, write_instance

    candidate_set = "ALPHA" if retry else "POPMUSIC"
    search = ["MOVE_TYPE = 3", "MAX_BREADTH = 5", "PATCHING_C = 0", "PATCHING_A = 0"] if retry else [
        "MOVE_TYPE = 5", "PATCHING_C = 3", "PATCHING_A = 2"]
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        folder = Path(tmp)
        write_instance(folder / "instance.tsp", points)
        parameters = ["PROBLEM_FILE = instance.tsp", "OUTPUT_TOUR_FILE = result.tour", "RUNS = 1",
                      "TRACE_LEVEL = 0", "STOP_AT_OPTIMUM = NO", f"TIME_LIMIT = {REFERENCE_TIME}", f"SEED = {seed}",
                      f"CANDIDATE_SET_TYPE = {candidate_set}", "MAX_CANDIDATES = 20", "SUBGRADIENT = NO",
                      "PRECISION = 1", *search]
        (folder / "run.par").write_text("\n".join(parameters) + "\n")
        try:
            child = subprocess.run([str(executable), "run.par"], cwd=folder, timeout=REFERENCE_WALL_TIMEOUT, check=False,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if child.returncode:
                return None, "error"
            status = "completed"
        except subprocess.TimeoutExpired:
            status = "timeout_with_tour"
        try:
            return read_lkh_tour(folder / "result.tour", len(points)), status
        except (OSError, ValueError):
            return None, "timeout" if status == "timeout_with_tour" else "missing_tour"


def label_reference(executable, scratch, entry):
    index, points = entry
    tours, statuses = [], []
    for retry in (False, True):
        for run in range(2):
            seed = REFERENCE_SEED + index * 2 + run
            tour, status = reference_attempt(executable, scratch, points, seed, retry=retry)
            statuses.append(f"retry_{status}" if retry else status)
            if tour is not None:
                tours.append(tour)
        if tours:
            break
    if not tours:
        raise RuntimeError(f"No valid offline LKH3 reference for index {index}: {statuses}")
    lengths = [path_lengths(points[tour], closed=True) for tour in tours]
    best = int(np.argmin(lengths))
    return tours[best], lengths[best], statuses


def prepare(root, output, lkh_path, workers, smoke):
    data_dir = output / "cohorts"
    data_dir.mkdir(parents=True, exist_ok=True)
    previous = root / "datasets/tsp-neural-closing/splits/splits.json"
    counts = {name: [1] * len(FAMILY_ORDER) if smoke else list(sizes)
              for name, (_, sizes) in SPLITS.items()}
    source = dict(smoke=smoke, cases=counts, families=list(FAMILY_ORDER),
                  coordinate_seeds={name: pair[0] for name, pair in SPLITS.items()},
                  generator="Independent NumPy synthetic generator inspired by MSVDRP Appendix A.2",
                  generator_sha256=sha256(Path(__file__)),
                  cycler="D16 coordinate fingerprint", reference_metric="euclidean",
                  reference="best original-coordinate length among valid offline LKH3 tours",
                  reference_attempts=dict(seeds=2, candidate_set="POPMUSIC", limit_seconds=REFERENCE_TIME,
                                          wall_timeout_seconds=REFERENCE_WALL_TIMEOUT),
                  reference_retry=dict(trigger="neither initial call returned a valid tour", seeds=2,
                                       candidate_set="ALPHA", move_type=3, max_breadth=5, patching=False,
                                       limit_seconds=REFERENCE_TIME, wall_timeout_seconds=REFERENCE_WALL_TIMEOUT),
                  reference_seed=REFERENCE_SEED,
                  lkh_sha256=sha256(lkh_path), previous_splits_sha256=sha256(previous))
    lock_json(data_dir / "preparation.json", source)
    manifest_path = data_dir / "splits.json"
    if manifest_path.exists():
        return checked_manifest(output, smoke)
    seen, raw_count = excluded_orbits(root, previous)
    excluded = len(seen)
    scratch = output / "reference-scratch"
    scratch.mkdir(exist_ok=True)
    label = partial(label_reference, lkh_path.resolve(), scratch)
    groups = {}
    for split_index, (name, (seed, _)) in enumerate(SPLITS.items()):
        rng = np.random.default_rng(seed)
        points, ids, orbits, families = [], [], [], []
        for family, count in zip(FAMILY_ORDER, counts[name]):
            for _ in range(count):
                coords = synthetic(rng, 64 if smoke else 1000, family)
                fingerprint = orbit_key(coords)
                if fingerprint in seen:
                    raise ValueError(f"Synthetic coordinates overlap a prior or current split: {name}/{family}")
                seen.add(fingerprint)
                points.append(coords)
                families.append(family)
                ids.append(instance_id(coords))
                orbits.append(fingerprint)
        indexed = enumerate(points, 1000 * split_index)
        labeled = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(label, indexed):
                labeled.append(result)
                if len(labeled) % 32 == 0:
                    print(f"references {name}: {len(labeled)}/{len(points)}", flush=True)
        tours, references, statuses = zip(*labeled)
        path = data_dir / f"{name}.npz"
        save_arrays(path, points=np.stack(points), ids=np.asarray(ids), orbits=np.asarray(orbits),
                    families=np.asarray(families), references=np.asarray(references), tours=np.asarray(tours))
        groups[name] = dict(sha256=sha256(path), counts=dict(zip(FAMILY_ORDER, counts[name])),
                            lkh_statuses={status: sum(row.count(status) for row in statuses)
                                          for status in sorted({status for row in statuses for status in row})})
        print(f"prepared {name}: {len(ids)} distinct instances", flush=True)
    write_json(manifest_path, dict(source=source, splits=groups, prior_graphs=raw_count, excluded_orbits=excluded))
    return checked_manifest(output, smoke)


def checked_manifest(output, smoke):
    path = output / "cohorts/splits.json"
    manifest = json.loads(path.read_text())
    if manifest["source"]["smoke"] != smoke:
        raise ValueError("The split directory uses a different smoke mode")
    for name, information in manifest["splits"].items():
        if sha256(path.parent / f"{name}.npz") != information["sha256"]:
            raise ValueError(f"Frozen coordinates or references changed for {name}")
    return manifest


def load_cohort(output, name):
    with np.load(output / f"cohorts/{name}.npz", allow_pickle=False) as data:
        return Cohort(data["ids"].tolist(), data["points"], data["references"], data["families"].tolist(),
                      "euclidean")


class MixedEndpoints(torch.nn.Module):
    """Decode the even square views with the gate and the odd views with fixed right."""

    def __init__(self, learned, right):
        super().__init__()
        self.learned = learned
        self.right = right

    def construct(self, frames):
        # ClosingSolver keeps each instance's eight frames consecutive and
        # uses chunks divisible by eight. Each selected frame is decoded once.
        if len(frames) % 8:
            raise ValueError("Mixed endpoint decoding requires complete eight-view groups")
        even = self.learned.construct(frames[::2])
        odd = self.right.construct(frames[1::2])
        actions = np.empty((len(frames), *even.shape[1:]), dtype=even.dtype)
        actions[::2] = even
        actions[1::2] = odd
        return actions


def endpoint(experiment, variant, path, gate_remaining=None):
    model = EndingModel(experiment.repo, experiment.lehd, variant, gate_remaining=gate_remaining)
    return model.load_heads(path).to(experiment.device).eval()


def model_for(experiment, variant, original, retrained):
    if variant in (COURSE_NATIVE, SIL):
        return experiment.solver(variant)
    if variant == MIXED:
        model = MixedEndpoints(endpoint(experiment, LEARNED, original), endpoint(experiment, RIGHT, original))
    elif variant == RIGHT:
        model = endpoint(experiment, RIGHT, original)
    else:
        model = endpoint(experiment, LEARNED, retrained if variant == RETRAINED else original,
                         gate_remaining=256 if variant == LATE else None)
    return ClosingSolver(model, view_batch=64)


def evaluate(experiment, split, cohort, variant, original, retrained, *, smoke):
    folder = experiment.output / split / variant
    folder.mkdir(parents=True, exist_ok=True)
    mode = COURSE if variant == COURSE_NATIVE else SQUARE
    checksum = sha256(retrained if variant == RETRAINED else original) if variant not in (COURSE_NATIVE, SIL) else None
    lock_json(folder / "config.json", dict(mode=mode, checkpoint=checksum, ids=cohort.keys,
                                          framework=str(torch.__version__), device=str(experiment.device),
                                          cuda=torch.cuda.get_device_name(experiment.device)
                                          if experiment.device.type == "cuda" else None))
    target = folder / "routes.jsonl"
    if target.exists() and target.with_suffix(".json").exists():
        return read_metrics(target)
    print(f"evaluating {split}/{variant}", flush=True)
    solver = model_for(experiment, variant, original, retrained)
    return benchmark(solver, cohort, mode, target, batch=8, latency=True,
                     latency_trials=len(FAMILY_ORDER) if smoke else LATENCY_TRIALS)


def compare(rows, control):
    groups = comparison(rows, control, resamples=RESAMPLES)
    uniform = groups["uniform"]["gap"]
    macro = float(np.mean([groups[name]["gap"] for name in FAMILIES]))
    macro_other = float(np.mean([groups[name]["other_gap"] for name in FAMILIES]))
    scores = dict(uniform_gap=uniform, shifted_macro_gap=macro,
                  shifted_macro_gap_other=macro_other,
                  shifted_macro_delta_pp=macro - macro_other,
                  shifted_wins=sum(groups[name]["wins"] for name in FAMILIES))

    rng = np.random.default_rng(REFERENCE_SEED)
    families = np.asarray([r["family"] for r in rows])
    delta = np.asarray([r["length"] - c["length"] for r, c in zip(rows, control)])
    refs = np.asarray([r["reference"] for r in rows])
    values = []
    for name in FAMILIES:
        idx = np.flatnonzero(families == name)
        draw = rng.choice(idx, size=(RESAMPLES, len(idx)))
        values.append(100 * delta[draw].sum(axis=1) / refs[draw].sum(axis=1))
    scores["shifted_macro_delta_ci95_pp"] = np.quantile(np.mean(values, axis=0), [.025, .975]).tolist()
    return dict(groups=groups, summary=scores)


def report(output, split, results):
    pairs = {}
    for name, rows in results.items():
        folder = output / split / name
        pairs[name] = dict(against_course=compare(rows, results[COURSE_NATIVE]),
                           against_learned=compare(rows, results[LEARNED]),
                           timing=json.loads((folder / "routes.json").read_text()),
                           distinct_tours=float(np.mean([r["distinct_tours"] for r in rows])))
        if name == MIXED:
            pairs[name]["against_right"] = compare(rows, results[RIGHT])
    write_json(output / f"{split}.json", pairs)
    return pairs


def choose(validation):
    baseline = validation[LEARNED]["against_course"]["summary"]
    decisions = {}
    for name in (RIGHT, MIXED, LATE, RETRAINED):
        s = validation[name]["against_course"]["summary"]
        groups = validation[name]["against_course"]["groups"]
        decisions[name] = dict(eligible=(s["uniform_gap"] <= baseline["uniform_gap"] + .05
                                         and s["shifted_macro_gap"] < baseline["shifted_macro_gap"]
                                         and s["shifted_wins"] >= baseline["shifted_wins"]),
                               score=.5 * (s["uniform_gap"] + s["shifted_macro_gap"]),
                               worst=max(groups[family]["gap"] for family in FAMILIES),
                               latency=validation[name]["timing"]["latency_median"])
    eligible = [name for name, details in decisions.items() if details["eligible"]]
    chosen = min(eligible, key=lambda name: (decisions[name]["score"], decisions[name]["worst"],
                                              decisions[name]["latency"], name)) if eligible else LEARNED
    return chosen, decisions


def run(root, output, device, states_per_phase, gate_batch, smoke):
    from .gate_training import train_gate

    manifest = checked_manifest(output, smoke)
    experiment = ClosingExperiment(root, output, device)
    previous = root / "outputs/tsp-neural-closing"
    old_model = previous / "weights/bidirectional/step-000500.pt"
    old_choice = json.loads((previous / "selection.json").read_text())
    if sha256(old_model) != old_choice["checkpoint_sha256"][str(old_model)]:
        raise ValueError("The original bidirectional checkpoint differs from the published selection")
    sources = ("next_gate_eval.py", "gate_training.py", "ending.py", "closing_decode.py", "direct_lehd.py",
               "direct_decode.py", "direct_metrics.py", "solver.py")
    parent = Path(__file__).parent
    lock_json(output / "experiment.json", dict(
        splits=sha256(output / "cohorts/splits.json"), sources={name: sha256(parent / name) for name in sources},
        weights={path.name: sha256(path) for path in (old_model, experiment.lehd, experiment.sil, experiment.geometry)},
        training=sha256(experiment.train_data), smoke=smoke, states_per_phase=states_per_phase, gate_batch=gate_batch,
        strategies={RIGHT: "all eight fixed right", LEARNED: "all eight learned", MIXED: "even learned, odd right",
                    LATE: "fixed right above 256 cities left", RETRAINED: "all eight newly trained gate"},
        selection=dict(uniform_gap_max_regression_pp=.05, shifted_macro_gap="strictly lower",
                       shifted_course_wins="at least equal", rank=["balanced Gap", "worst shifted Gap", "latency"])))

    validation = load_cohort(output, "validation")
    candidate = output / "retrained.pt"
    experiment.status("zero_training_validation")
    validated = {name: evaluate(experiment, "validation", validation, name, old_model, candidate, smoke=smoke)
                 for name in (COURSE_NATIVE, LEARNED, RIGHT, MIXED, LATE, SIL)}
    report(output, "validation", validated)
    experiment.status("training_endpoint_gate")
    points, _ = load_training(experiment.train_data)
    train_gate(endpoint(experiment, LEARNED, old_model), points, candidate, source_checkpoint=old_model,
               data_digest=sha256(experiment.train_data), states_per_phase=states_per_phase, batch_size=gate_batch)
    del points
    experiment.status("retrained_validation")
    validated[RETRAINED] = evaluate(experiment, "validation", validation, RETRAINED, old_model, candidate, smoke=smoke)
    validation_report = report(output, "validation", validated)
    chosen, decisions = choose(validation_report)
    chosen_weights = candidate if chosen == RETRAINED else old_model
    lock_json(output / "selection.json", dict(strategy=chosen, checkpoint_sha256=sha256(chosen_weights),
                                            validation_sha256=sha256(output / "validation.json"),
                                            blind_sha256=manifest["splits"]["blind"]["sha256"], candidates=decisions))

    experiment.status("blind_evaluation_frozen_selection")
    blind = load_cohort(output, "blind")
    variants = dict.fromkeys((COURSE_NATIVE, LEARNED, RIGHT, SIL, chosen))
    tested = {name: evaluate(experiment, "blind", blind, name, old_model, candidate, smoke=smoke) for name in variants}
    report(output, "blind", tested)
    experiment.status("completed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/nfs1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "run", "all"), default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lkh", type=Path)
    parser.add_argument("--reference-workers", type=int, default=6)
    parser.add_argument("--states-per-phase", type=int, default=128)
    parser.add_argument("--gate-batch", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".experiment.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.stage in ("prepare", "all"):
                write_json(output / "status.json", dict(stage="preparing_locked_splits", time=time.time()))
                prepare(root, output, args.lkh or root / "code/vendor/LKH3/LKH", args.reference_workers, args.smoke)
                write_json(output / "status.json", dict(stage="splits_ready", time=time.time()))
            if args.stage in ("run", "all"):
                run(root, output, args.device, args.states_per_phase, args.gate_batch, args.smoke)
        except Exception as exc:
            status = output / "status.json"
            old = json.loads(status.read_text()) if status.exists() else {}
            write_json(status, dict(stage="failed", failed_stage=old.get("stage"), error=str(exc), time=time.time()))
            raise


if __name__ == "__main__":
    main()
