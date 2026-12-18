"""The submitted model uses four fixed strategies over eight independent D4 views."""
import time

import numpy as np
import torch

from .closing_decode import ClosingSolver, distinct_cycles, edge_diagnostics, replay
from .direct_decode import SQUARE, transformed
from .tour_geometry import path_lengths, synchronize


# Same order as the frozen experiment. Each strategy gets one rotation and one reflection.
VIEW_IDS = tuple(range(8))
STRATEGY_CODES = (0, 0, 1, 1, 2, 2, 3, 3)


class MultiSolver(ClosingSolver):
    """The decoder commits every edge once. Only the original distances select the winner."""

    @torch.inference_mode()
    def solve_many(self, coords, *, mode=SQUARE, metric="euclidean", include_views=False):
        points = np.asarray(coords, dtype=np.float64)
        if (mode != SQUARE or metric not in ("euclidean", "EUC_2D") or points.ndim != 3
                or len(points) < 1 or points.shape[1] < 3 or points.shape[2] != 2
                or not np.isfinite(points).all()):
            raise ValueError("Multi expects finite 2-D points and eight fixed square views")
        results = []
        for x in points:
            synchronize(self.device)
            start = time.perf_counter()
            frames = np.stack([transformed(x, SQUARE, i) for i in VIEW_IDS])
            edges = self.model.construct_with_codes(frames, STRATEGY_CODES)
            paths = np.asarray([replay(trace, len(x)) for trace in edges])
            if not np.array_equal(paths, np.asarray(edges)[:, :, 0]):
                raise ValueError("Decoded tour differs from committed directed edges")
            lengths = path_lengths(x[paths], metric == "EUC_2D", closed=True)
            choice = int(lengths.argmin())
            route = paths[choice]
            synchronize(self.device)
            row = dict(tour=route.tolist(), length=float(lengths[choice]), view=choice,
                       view_ids=list(VIEW_IDS), strategy_codes=list(STRATEGY_CODES),
                       view_lengths=lengths.tolist(), distinct_tours=distinct_cycles(paths),
                       seconds=time.perf_counter()-start,
                       **edge_diagnostics(x, route, edges[choice], metric))
            if include_views:
                row.update(view_tours=paths.tolist(), view_actions=np.asarray(edges).tolist())
            results.append(row)
        return results
