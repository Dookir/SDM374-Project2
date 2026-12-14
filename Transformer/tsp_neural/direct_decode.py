"""Construction and exact scoring for the three coordinate-to-tour models."""
from contextlib import nullcontext
import math
import time

import numpy as np
import torch

from .tour_geometry import normalize, path_lengths, synchronize, view


SINGLE = "single"
SQUARE = "square"
ROTATION = "rotation"
COURSE = "course-fusion"
VIEWS = (SQUARE, ROTATION)


def transformed(points, mode, index):
    if mode in (SINGLE, SQUARE):
        return normalize(view(points, index))
    if mode == ROTATION:
        if index % 2 == 0:
            square_index = (0, 5, 3, 6)[index // 2]
            return normalize(view(points, square_index))
        angle = index * math.pi / 4
        c, s = math.cos(angle), math.sin(angle)
        center = (points.min(axis=-2, keepdims=True) + points.max(axis=-2, keepdims=True)) / 2
        return normalize((points - center) @ np.array([[c, s], [-s, c]]))
    raise ValueError(f"Unknown view mode: {mode}")


def autocast(device, enabled):
    if device.type == "cuda" and enabled:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


class DirectSolver:
    def __init__(self, model, *, amp=False, view_batch=64):
        if view_batch < 8:
            raise ValueError("View batch must fit all eight views of one instance")
        self.model = model
        self.device = next(model.parameters()).device
        self.amp = amp
        self.view_batch = view_batch

    def solve(self, coords, *, mode=SINGLE, metric="euclidean"):
        return np.asarray(self.solve_many(np.asarray(coords)[None], mode=mode, metric=metric)[0]["tour"])

    def decode(self, points, *, neighbors=None, fused=False):
        cache = self.model.prepare(points) if neighbors is None else self.model.prepare(points, neighbors=neighbors)
        batch_size, count = points.shape[:2]
        batch = torch.arange(batch_size, device=self.device)
        start = torch.zeros_like(batch)
        previous = current = start
        nodes = [start]
        available = torch.arange(1, count, device=self.device).repeat(batch_size, 1)
        for remaining in range(count - 1, 1, -1):
            scores = self.model.logits(cache, available, start, current, previous, fused=fused)
            position = scores.argmax(dim=1)
            previous, current = current, available[batch, position]
            nodes.append(current)
            keep = torch.arange(remaining - 1, device=self.device)[None, :]
            available = available.gather(1, keep + (keep >= position[:, None]))
        nodes.append(available[:, 0])
        return torch.stack(nodes, dim=1).cpu().numpy()

    @torch.inference_mode()
    def solve_many(self, coords, *, mode=SINGLE, metric="euclidean", include_views=False):
        coords = np.asarray(coords, dtype=np.float64)
        if (coords.ndim != 3 or not len(coords) or coords.shape[1] < 3 or coords.shape[2] != 2
                or not np.isfinite(coords).all()):
            raise ValueError("Expected nonempty batches of at least three finite 2-D cities")
        if metric not in ("euclidean", "EUC_2D") or mode not in (SINGLE, *VIEWS, COURSE):
            raise ValueError("Unsupported distance or view mode")
        synchronize(self.device)
        started = time.monotonic()
        size, count, _ = coords.shape
        views = 8 if mode in VIEWS else 1
        raw = torch.as_tensor(coords, device=self.device, dtype=torch.float64)
        make_neighbors = getattr(self.model, "build_neighbors", None)
        neighbors = make_neighbors(raw) if make_neighbors is not None else None
        if neighbors is not None:
            neighbors = neighbors.repeat_interleave(views, dim=0)
        if mode == COURSE:
            inputs = raw.float()
            if metric == "EUC_2D":
                low = inputs.amin(dim=(1, 2), keepdim=True)
                inputs = (inputs - low) / (inputs.amax(dim=(1, 2), keepdim=True) - low).clamp_min(1e-12)
        else:
            data = np.stack([transformed(coords, mode, i) for i in range(views)], axis=1)
            inputs = torch.as_tensor(data.reshape(-1, count, 2), device=self.device, dtype=torch.float32)
        step = self.view_batch if mode != COURSE else max(1, self.view_batch // 8)
        chunks = []
        with autocast(self.device, self.amp):
            for i in range(0, len(inputs), step):
                table = None if neighbors is None else neighbors[i:i + step]
                chunks.append(self.decode(inputs[i:i + step], neighbors=table, fused=mode == COURSE))
        tours = np.concatenate(chunks).reshape(size, views, count)
        if not (np.sort(tours, axis=-1) == np.arange(count)).all() or not (tours[:, :, 0] == 0).all():
            raise RuntimeError("The decoder must return permutations starting at city 0")
        lengths = path_lengths(coords[np.arange(size)[:, None, None], tours], metric == "EUC_2D", closed=True)
        selected = lengths.argmin(axis=1)
        seconds = (time.monotonic() - started) / size
        rows = []
        for i, index in enumerate(selected):
            row = dict(tour=tours[i, index].tolist(), length=float(lengths[i, index]),
                       view=int(index), view_lengths=lengths[i].tolist(), seconds=seconds)
            if include_views:
                row["view_tours"] = tours[i].tolist()
            rows.append(row)
        return rows
