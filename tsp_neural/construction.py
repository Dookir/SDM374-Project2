"""Course submission solver with exactly eight independently constructed tours."""
import hashlib
import time

import numpy as np

from .geometry import GeometryHead
from .model import load_checkpoint, load_policy
from .solver import NeuralSolver, path_lengths


class ConstructionSolver:
    def __init__(self, model, geometry=None, amp=False, decode_nodes=12000):
        self.decoder = NeuralSolver(model, geometry=geometry, amp=amp, decode_nodes=decode_nodes)
        self.device = self.decoder.device

    def solve(self, coords, *, integer=False):
        """Return a zero-indexed permutation, with an implicit return to city 0."""
        return self.solve_many(np.asarray(coords)[None], integer=integer)[0][0]

    def solve_many(self, coords, *, integer=False, include_views=False):
        coords = np.asarray(coords, dtype=np.float64)
        if (coords.ndim != 3 or coords.shape[0] < 1 or coords.shape[2] != 2 or coords.shape[1] < 3
                or not np.isfinite(coords).all()):
            raise ValueError("Expected nonempty batches of at least three finite 2-D coordinates")
        started = time.monotonic()
        tours = self.decoder.construct_views(coords, 8)
        if not (np.sort(tours, axis=2) == np.arange(coords.shape[1])).all():
            raise ValueError("A view did not produce a Hamiltonian cycle")
        lengths = path_lengths(coords[np.arange(len(coords))[:, None, None], tours], integer, closed=True)
        smallest = lengths.argmin(axis=1)
        seconds = (time.monotonic() - started) / len(coords)
        rows = []
        for i, index in enumerate(smallest):
            info = {"initial_length": float(lengths[i, index]), "augmentation": int(index),
                    "view_lengths": lengths[i].tolist(), "windows": 0, "accepted_windows": 0,
                    "seconds": seconds}
            if include_views:
                info["view_tours"] = tours[i].tolist()
            rows.append((tours[i, index], info))
        return rows


def load_construction(checkpoint, device, geometry_path=None, amp=False, decode_nodes=12000):
    model = load_policy(checkpoint, device)
    geometry = None
    if geometry_path is not None:
        state = load_checkpoint(geometry_path)
        if state["sil_sha256"] != hashlib.sha256(checkpoint.read_bytes()).hexdigest():
            raise ValueError("The geometry checkpoint was trained against a different SIL checkpoint")
        geometry = GeometryHead()
        geometry.load_state_dict(state["geometry"])
        geometry.to(device).eval()
    return ConstructionSolver(model, geometry, amp=amp, decode_nodes=decode_nodes)
