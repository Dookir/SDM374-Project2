"""Verify immutable edge construction and score complete, independently decoded views."""
import time

import numpy as np
import torch

from .direct_decode import COURSE, SINGLE, SQUARE, transformed
from .direct_metrics import validate_output
from .tour_geometry import path_lengths, synchronize


def replay(actions, size):
    """Require a path forest at every step before the final Hamiltonian closure."""
    actions = np.asarray(actions)
    if (size < 3 or actions.shape != (size, 2) or actions.dtype.kind not in "iu"
            or (actions < 0).any() or (actions >= size).any()):
        raise ValueError("Expected one in-range integer edge action per city")
    parent = list(range(size))
    adjacency = [[] for _ in range(size)]
    outgoing = [[] for _ in range(size)]

    def root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for step, (a, b) in enumerate(actions.tolist()):
        if a == b or len(adjacency[a]) == 2 or len(adjacency[b]) == 2:
            raise ValueError(f"Invalid degree or loop at edge action {step}")
        left, right = root(a), root(b)
        if (left == right) != (step == size - 1):
            raise ValueError(f"Invalid component merger or final closure at edge action {step}")
        if left != right:
            parent[left] = right
        adjacency[a].append(b)
        adjacency[b].append(a)
        outgoing[a].append(b)
    if any(len(neighbors) != 2 for neighbors in adjacency):
        raise ValueError("A completed trace must use both ends of every city")

    # Directed traces retain their generated orientation, including a precommitted return edge.
    directed = all(len(neighbors) == 1 for neighbors in outgoing)
    tour = [0, outgoing[0][0] if directed else adjacency[0][0]]
    while len(tour) < size:
        previous, current = tour[-2:]
        a, b = adjacency[current]
        tour.append(b if a == previous else a)
    if len(set(tour)) != size or tour[0] not in adjacency[tour[-1]]:
        raise ValueError("The final edges do not form one Hamiltonian cycle")
    return tour


def tours_to_actions(tours):
    tours = np.asarray(tours)
    return np.stack((tours, np.roll(tours, -1, axis=-1)), axis=-1)


def distinct_cycles(tours):
    return len({min(tour, (tour[0], *tour[:0:-1])) for tour in map(tuple, tours)})


def certify_output(points, row, view_count, metric):
    validate_output(points, row, view_count, metric)
    actions = row["view_actions"]
    if len(actions) != view_count:
        raise ValueError("The trace count differs from the number of decoded views")
    if any(replay(trace, len(points)) != tour for trace, tour in zip(actions, row["view_tours"])):
        raise ValueError("Saved actions do not generate the submitted tours")


def edge_diagnostics(points, tour, actions, metric):
    points = np.asarray(points)
    tour = np.asarray(tour)
    edge_lengths = np.linalg.norm(points[np.roll(tour, -1)] - points[tour], axis=-1)
    pairs = np.asarray(actions)
    additions = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=-1)
    if metric == "EUC_2D":
        edge_lengths = np.floor(edge_lengths + .5)
        additions = np.floor(additions + .5)
    return {
        "return_edge": float(edge_lengths[-1]),
        "entry_to_last_city": float(edge_lengths[-2]),
        "start_incident_edges": float(edge_lengths[-1] + edge_lengths[0]),
        "final_20_tour_edges": float(edge_lengths[-20:].sum()),
        "last_committed_edge": float(additions[-1]),
        "final_5_commitments": float(additions[-5:].sum()),
        "final_20_commitments": float(additions[-20:].sum()),
        "longest_edge": float(edge_lengths.max()),
    }


class ClosingSolver:
    """Apply a constructor once per view and replay its complete sequence of edge decisions."""
    validate_output = staticmethod(certify_output)

    def __init__(self, model=None, *, baseline=None, shortest=False, view_batch=8, raw_single=False):
        if (model is None) == (baseline is None) or view_batch < 1:
            raise ValueError("Provide one model or baseline and a positive view batch")
        self.model = model
        self.baseline = baseline
        self.shortest = shortest
        self.view_batch = view_batch
        self.raw_single = raw_single
        self.device = baseline.device if baseline is not None else next(model.parameters()).device

    def solve(self, coords, *, mode=SQUARE, metric="euclidean"):
        """Return the city order for one graph, with zero-based IDs and implicit closure."""
        return self.solve_many(np.asarray(coords)[None], mode=mode, metric=metric)[0]["tour"]

    @torch.inference_mode()
    def solve_many(self, coords, *, mode=SINGLE, metric="euclidean", include_views=False):
        coords = np.asarray(coords, dtype=np.float64)
        if (coords.ndim != 3 or not len(coords) or coords.shape[1] < 3 or coords.shape[2] != 2
                or not np.isfinite(coords).all() or metric not in ("euclidean", "EUC_2D")
                or mode not in (SINGLE, SQUARE, COURSE)):
            raise ValueError("Invalid coordinate batch, view mode, or distance metric")
        synchronize(self.device)
        started = time.monotonic()
        size, count, _ = coords.shape
        view_count = 8 if mode == SQUARE else 1
        if self.baseline is not None:
            results = self.baseline.solve_many(coords, mode=mode, metric=metric, include_views=True)
            actions = tours_to_actions([row["view_tours"] for row in results])
        else:
            if mode == COURSE:
                raise ValueError("Course view fusion is available only for the course baseline")
            frames = (coords[:, None] if self.raw_single and mode == SINGLE else
                      np.stack([transformed(coords, mode, i) for i in range(view_count)], axis=1))
            frames = frames.reshape(-1, count, 2)
            kwargs = {"shortest": True} if self.shortest else {}
            chunks = [self.model.construct(frames[i:i + self.view_batch], **kwargs)
                      for i in range(0, len(frames), self.view_batch)]
            actions = np.concatenate(chunks).reshape(size, view_count, count, 2)
        tours = np.array([[replay(trace, count) for trace in group] for group in actions])
        lengths = path_lengths(coords[np.arange(size)[:, None, None], tours], metric == "EUC_2D", closed=True)
        synchronize(self.device)
        seconds = (time.monotonic() - started) / size
        rows = []
        for idx, view in enumerate(lengths.argmin(axis=1)):
            route = tours[idx, view]
            row = dict(tour=route.tolist(), length=float(lengths[idx, view]), view=int(view),
                       view_lengths=lengths[idx].tolist(), distinct_tours=distinct_cycles(tours[idx]),
                       seconds=seconds, **edge_diagnostics(coords[idx], route, actions[idx, view], metric))
            if include_views:
                row.update(view_tours=tours[idx].tolist(), view_actions=actions[idx].tolist())
            rows.append(row)
        return rows
