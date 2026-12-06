"""Attribute edge costs to a fixed reference and compare model and baseline traces."""
import argparse
from collections import defaultdict
from itertools import zip_longest
import json
from pathlib import Path

import numpy as np

from .closing_decode import edge_diagnostics, replay, tours_to_actions
from .data import instance_id, ttpl_cases, write_json
from .solver import validate_tour


def _permutation(tour, size):
    array = np.asarray(tour)
    if array.dtype.kind not in "iu":
        raise ValueError("Expected integer city IDs")
    return validate_tour(array, size)


def _lengths(points, tour, metric):
    d = np.linalg.norm(points[np.roll(tour, -1)] - points[tour], axis=-1)
    return np.floor(d + .5) if metric == "EUC_2D" else d


def tour_diagnostics(points, tour, *, metric="euclidean", reference_tour=None, actions=None):
    """Return costs in original units. Tour order and commitment order are distinct."""
    points = np.asarray(points, dtype=np.float64)
    if (metric not in ("EUC_2D", "euclidean") or points.ndim != 2 or points.shape[1] != 2
            or len(points) < 3 or not np.isfinite(points).all()):
        raise ValueError("Expected finite 2D points and a supported metric")
    tour = _permutation(tour, len(points))
    if tour[0] != 0:
        raise ValueError("Expected the saved city order to start at 0")
    if actions is None:
        actions = tours_to_actions(tour)
    elif not np.array_equal(replay(actions, len(tour)), tour):
        raise ValueError("The selected action trace does not produce the saved tour")
    costs = _lengths(points, tour, metric)
    out = edge_diagnostics(points, tour, actions, metric)
    out["length"] = float(costs.sum())
    if reference_tour is None:
        return out
    ref = _permutation(reference_tour, len(points))
    ref_costs = _lengths(points, ref, metric)
    local = np.empty(len(ref), dtype=np.float64)
    local[ref] = .5 * (np.roll(ref_costs, 1) + ref_costs)
    extra = costs - .5 * (local[tour] + local[np.roll(tour, -1)])
    if not np.isclose(extra.sum(), out["length"] - ref_costs.sum(), atol=1e-9, rtol=1e-10):
        raise ValueError("Local excess costs do not sum to total excess length")
    out.update(return_edge_excess=float(extra[-1]), entry_to_last_city_excess=float(extra[-2]),
               final_20_tour_edges_excess=float(extra[-20:].sum()),
               start_incident_excess=float(costs[0] + costs[-1] - 2 * local[0]),
               reference_tour_length=float(ref_costs.sum()))
    return out


def _dataset(path, integer):
    if integer:
        for _, normalized, ref in ttpl_cases(path, csv=True):
            yield instance_id(normalized), np.rint(normalized * 1e6), float(np.rint(ref * 1e6)), None
        return
    with path.open() as stream:
        for line in stream:
            if line.strip():
                raw, route = line.split("output", 1)
                points = np.fromstring(raw, sep=" ", dtype=np.float64).reshape(-1, 2)
                tour = np.fromstring(route, sep=" ", dtype=np.int64) - 1
                if len(tour) == len(points) + 1 and tour[0] == tour[-1]:
                    tour = tour[:-1]
                _permutation(tour, len(points))
                yield instance_id(points), points, float(_lengths(points, tour, "euclidean").sum()), tour


def _routes(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _checked_diagnostics(record, case, metric):
    key, points, reference, tour = case
    if key != record["id"] or reference <= 0 or not np.isclose(reference, record["reference"], rtol=1e-10, atol=1e-9):
        raise ValueError("Route coordinates, order or reference differ from the dataset")
    actions = record.get("view_actions")
    if actions is not None:
        actions = actions[record["view"]]
    out = tour_diagnostics(points, record["tour"], metric=metric, reference_tour=tour, actions=actions)
    if not np.isclose(out["length"], record["length"], rtol=1e-11, atol=1e-9):
        raise ValueError("Route length disagrees with the saved length")
    out.pop("reference_tour_length", None)
    return out


def evaluate_diagnostics(dataset, routes, *, integer=False, baseline_routes=None):
    """Recompute all diagnostics on matched saved routes; report costs as % of reference."""
    groups = defaultdict(list)
    inputs = [_dataset(Path(dataset), integer), _routes(routes)]
    if baseline_routes is not None:
        inputs.append(_routes(baseline_routes))
    seen = set()
    metric = "EUC_2D" if integer else "euclidean"
    for entries in zip_longest(*inputs):
        if any(entry is None for entry in entries):
            raise ValueError("Dataset and route counts differ")
        case, record = entries[:2]
        if case[0] in seen:
            raise ValueError("Duplicate instance in diagnostics")
        seen.add(case[0])
        values = _checked_diagnostics(record, case, metric)
        baseline = {}
        if baseline_routes is not None:
            if entries[2]["family"] != record["family"]:
                raise ValueError("Baseline family differs from model family")
            baseline = _checked_diagnostics(entries[2], case, metric)
        groups["all"].append((case[2], values, baseline))
        groups[record["family"]].append((case[2], values, baseline))
    if not seen:
        raise ValueError("Empty diagnostic cohort")
    summary = {}
    for family, rows in groups.items():
        references = np.array([r[0] for r in rows])
        def normalized(values):
            return float(100 * (np.mean(values / references) if integer else values.sum() / references.sum()))
        costs, changes = {}, {}
        for field in rows[0][1]:
            observed = np.array([r[1][field] for r in rows])
            costs[field] = normalized(observed)
            if baseline_routes is not None:
                changes[field] = normalized(observed - np.array([r[2][field] for r in rows]))
        result = {"count": len(rows), "gap_percent": costs["length"] - 100,
                  "cost_percent_of_reference": costs}
        if baseline_routes is not None:
            result["delta_vs_baseline_pp"] = changes
        summary[family] = result
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("routes", type=Path)
    parser.add_argument("--baseline-routes", type=Path)
    parser.add_argument("--integer", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate_diagnostics(args.dataset, args.routes, integer=args.integer, baseline_routes=args.baseline_routes)
    if args.output:
        write_json(args.output, result)
    else:
        print(json.dumps(result, indent=2))
