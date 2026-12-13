"""Paired measurements for complete neural tours."""
from collections import defaultdict
from dataclasses import dataclass
import json
import time

import numpy as np
import torch

from .data import instance_id, ttpl_cases, write_json
from .tour_geometry import path_lengths


@dataclass
class Cohort:
    keys: list
    points: np.ndarray
    references: np.ndarray
    families: list
    metric: str

    @classmethod
    def read(cls, path, metadata=None, integer=False):
        rows = list(ttpl_cases(path, csv=integer))
        points = np.stack([p for _, p, _ in rows])
        keys = [instance_id(p) for p in points]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Repeated coordinates in {path}")
        by_id = {} if metadata is None else {row["id"]: row["family"] for row in metadata}
        if metadata is not None and set(keys) != by_id.keys():
            raise ValueError(f"Coordinates differ from the manifest for {path}")
        reference = np.array([length for _, _, length in rows], dtype=np.float64)
        if integer:
            points = np.rint(points * 1e6)
            reference = np.rint(reference * 1e6)
        if not np.isfinite(reference).all() or (reference <= 0).any():
            raise ValueError(f"Invalid reference length in {path}")
        return cls(keys, points, reference, [by_id.get(k, "uniform") for k in keys],
                   "EUC_2D" if integer else "euclidean")


def validate_output(points, row, count, metric):
    tours = np.asarray(row["view_tours"])
    if (tours.shape != (count, len(points)) or not (np.sort(tours, axis=1) == np.arange(len(points))).all()
            or (tours[:, 0] != 0).any()):
        raise ValueError("Invalid construction trace")
    lengths = path_lengths(points[tours], metric == "EUC_2D", closed=True)
    index = int(lengths.argmin())
    if (row["view"] != index or not np.array_equal(row["tour"], tours[index])
            or not np.array_equal(row["view_lengths"], lengths) or row["length"] != lengths[index]):
        raise ValueError("The submitted route differs from the best unmodified neural output")


def benchmark(solver, cohort, mode, output, *, batch=8, latency=False, reference_tours=None, latency_trials=16):
    import os

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    count = 8 if mode in ("square", "rotation") else 1
    kwargs = dict(mode=mode, metric=cohort.metric, include_views=True)
    size = len(cohort.keys)
    validator = getattr(solver, "validate_output", validate_output)
    solver.solve_many(cohort.points[:min(size, batch)], **kwargs)
    if solver.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(solver.device)
    rows = []
    elapsed = 0.0
    with temporary.open("w") as stream:
        for offset in range(0, size, batch):
            points = cohort.points[offset:offset + batch]
            started = time.monotonic()
            decoded = solver.solve_many(points, **kwargs)
            elapsed += time.monotonic() - started
            for idx, (point, row) in enumerate(zip(points, decoded), offset):
                key = cohort.keys[idx]
                if reference_tours is not None and row["tour"] != reference_tours[key]:
                    row["timed_batch_matches_course"] = False
                    tour = reference_tours[key]
                    length = float(path_lengths(point[tour], cohort.metric == "EUC_2D", closed=True))
                    row.update(tour=tour, view=0, view_tours=[tour], length=length, view_lengths=[length])
                    if "view_actions" in row:
                        raise ValueError("A certified benchmark must use the actual course construction trace")
                elif reference_tours is not None:
                    row["timed_batch_matches_course"] = True
                validator(point, row, count, cohort.metric)
                row.update(id=key, family=cohort.families[idx], windows=0,
                           reference=float(cohort.references[idx]))
                rows.append({k: v for k, v in row.items() if k not in ("view_tours", "view_actions", "tour")})
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    timings = dict(batch_size=batch, batch_seconds=elapsed, instances_per_second=size / elapsed, valid_tours=size)
    if reference_tours is not None:
        timings["timed_batch_routes_matching_course"] = sum(r["timed_batch_matches_course"] for r in rows)
    if solver.device.type == "cuda":
        timings["peak_cuda_mib"] = torch.cuda.max_memory_allocated(solver.device) / 2**20
    if latency:
        solver.solve_many(cohort.points[:1], **kwargs)
        by_family = defaultdict(list)
        for idx, family in enumerate(cohort.families):
            by_family[family].append(idx)
        quota = max(1, latency_trials // len(by_family))
        indices = [i for group in by_family.values() for i in group[::max(1, len(group) // quota)][:quota]]
        trials = [solver.solve_many(cohort.points[i:i + 1], **kwargs)[0]["seconds"] for i in indices]
        timings.update(latency_cases=len(trials), latency_median=float(np.median(trials)),
                       latency_p95=float(np.quantile(trials, .95)))
    os.replace(temporary, output)
    write_json(output.with_suffix(".json"), timings)
    return rows


def read_metrics(output):
    with output.open() as stream:
        return [{key: value for key, value in json.loads(line).items()
                 if key not in ("tour", "view_tours", "view_actions")}
                for line in stream]


def gap(lengths, references, per_instance=False):
    return float(100 * (np.mean(lengths / references) - 1 if per_instance else lengths.sum() / references.sum() - 1))


def wtl(difference):
    wins = int((difference < -1e-8).sum())
    ties = int((abs(difference) <= 1e-8).sum())
    return dict(wins=wins, ties=ties, losses=len(difference) - wins - ties, win_rate=wins / len(difference))


def comparison(rows, other, *, individual=False, resamples=0, concorde=None):
    if [r["id"] for r in rows] != [r["id"] for r in other]:
        raise ValueError("Paired evaluation requires identical case identities and order")
    refs = np.array([r["reference"] for r in rows])
    if not np.array_equal(refs, [r["reference"] for r in other]):
        raise ValueError("Paired evaluation uses different reference lengths")
    model = np.array([r["length"] for r in rows])
    baseline = np.array([r["length"] for r in other])
    delta = model - baseline
    all_indices = np.arange(len(rows))
    families = np.array([r["family"] for r in rows])
    groups = {family: all_indices[families == family] for family in sorted(set(families))}
    scores = {}
    for name, indices in {"all": all_indices, **groups}.items():
        lengths, ref, diff = model[indices], refs[indices], delta[indices]
        record = dict(count=len(indices), gap=gap(lengths, ref, individual),
                      other_gap=gap(baseline[indices], ref, individual), **wtl(diff))
        record["delta_gap_pp"] = record["gap"] - record["other_gap"]
        if concorde is not None:
            c = np.asarray([concorde[rows[i]["id"]] for i in indices])
            record.update(concorde_gap=gap(lengths, c), other_concorde_gap=gap(baseline[indices], c))
        if resamples:
            rng = np.random.default_rng(3742027)
            strata = list(groups.values()) if name == "all" else [indices]
            draw = np.concatenate([rng.choice(s, (resamples, len(s))) for s in strata], axis=1)
            d, r = delta[draw], refs[draw]
            gaps = 100 * (np.mean(d / r, axis=1) if individual else d.sum(axis=1) / r.sum(axis=1))
            record["delta_gap_ci95_pp"] = np.quantile(gaps, [.025, .975]).tolist()
            record["win_rate_ci95"] = np.quantile((d < -1e-8).mean(axis=1), [.025, .975]).tolist()
        scores[name] = record
    return scores
