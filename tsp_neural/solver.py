"""Greedy SIL construction and fixed-endpoint reconstruction."""
import time

import numpy as np
import torch


def view(coords, index):
    transformed = coords[..., ::-1] if index & 4 else coords
    return transformed * [-1 if index & 1 else 1, -1 if index & 2 else 1]


def normalize(coords):
    shifted = coords - coords.min(axis=-2, keepdims=True)
    return shifted / shifted.max(axis=(-1, -2), keepdims=True).clip(1e-12)


def path_lengths(coords, integer=False, closed=False):
    delta = np.roll(coords, -1, axis=-2) - coords if closed else np.diff(coords, axis=-2)
    distances = np.linalg.norm(delta, axis=-1)
    return (np.floor(distances + 0.5) if integer else distances).sum(axis=-1)


def validate_tour(tour, count):
    if tour.shape != (count,) or not np.array_equal(np.sort(tour), np.arange(count)):
        raise ValueError("Expected a permutation of all cities")
    return tour


def rotate_to_zero(tour):
    return np.roll(tour, -int(np.flatnonzero(tour == 0)[0]))


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class NeuralSolver:
    def __init__(self, model, head=None, window_batch=16, amp=False, geometry=None, decode_nodes=12000):
        self.model = model
        self.head = head
        self.geometry = geometry
        self.device = next(model.parameters()).device
        self.window_batch = window_batch
        self.decode_nodes = decode_nodes
        if min(self.window_batch, self.decode_nodes) < 1:
            raise ValueError("Batch sizes must be positive")
        self.amp = amp and self.device.type == "cuda"

    def tensor(self, coords):
        return torch.as_tensor(normalize(coords), dtype=torch.float32, device=self.device)

    @torch.inference_mode()
    def decode(self, coords, fixed_end=False, scales=None):
        """Batch of city sets with start index 0 and optional fixed last index."""
        normalized = normalize(coords)
        points = torch.as_tensor(normalized, dtype=torch.float32, device=self.device)
        if self.geometry is not None:
            if fixed_end:
                raise ValueError("The geometry head is trained only for complete tours")
            if scales is None:
                from .geometry import local_scales

                scales = local_scales(normalized)
            scales = torch.as_tensor(scales, dtype=points.dtype, device=self.device)
        batch_size, count = points.shape[:2]
        batch = torch.arange(batch_size, device=self.device)
        available = torch.arange(1, count - int(fixed_end), device=self.device).repeat(batch_size, 1)
        start = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        previous = current = start
        nodes = [current]
        with torch.autocast(self.device.type, enabled=self.amp, dtype=torch.bfloat16 if self.amp else None):
            encoded = self.model.encode(points)
            target = encoded[:, -1 if fixed_end else 0]
            for remaining in range(available.size(1), 1, -1):
                scores = self.model.decoder(target, encoded[batch, current],
                                            encoded[batch[:, None], available])
                if self.geometry is not None:
                    with torch.autocast(self.device.type, enabled=False):
                        residual = self.geometry(points, scales, start, previous, current, available)
                    scores = scores.float() + residual
                position = scores.argmax(dim=1)
                previous, current = current, available[batch, position]
                nodes.append(current)
                keep = torch.arange(remaining - 1, device=self.device)[None, :]
                available = available.gather(1, keep + (keep >= position[:, None]))
            if available.size(1):
                nodes.append(available[:, 0])
        if fixed_end:
            nodes.append(torch.full_like(current, count - 1))
        return torch.stack(nodes, dim=1).cpu().numpy()

    def construct_views(self, coords, augmentations):
        count = coords.shape[1]
        candidates = np.stack([view(coords, i) for i in range(augmentations)], axis=1)
        flat = candidates.reshape(-1, count, 2)
        chunk = max(1, self.decode_nodes // count)
        if self.geometry is None:
            chunks = [self.decode(flat[i:i + chunk]) for i in range(0, len(flat), chunk)]
        else:
            from .geometry import local_scales

            scales = np.repeat(local_scales(normalize(coords)), augmentations, axis=0)
            chunks = [self.decode(flat[i:i + chunk], scales=scales[i:i + chunk])
                      for i in range(0, len(flat), chunk)]
        return np.concatenate(chunks).reshape(len(coords), augmentations, count)

    def construct_many(self, coords, augmentations, integer=False):
        tours = self.construct_views(coords, augmentations)
        lengths = path_lengths(coords[np.arange(len(coords))[:, None, None], tours], integer, closed=True)
        best = lengths.argmin(axis=1)
        return tours[np.arange(len(coords)), best], best

    def windows(self, coords, tour, size, count, rng, policy):
        # Every city can be a start, including windows spanning the tour boundary.
        starts = rng.choice(len(tour), size=min(len(tour), count if policy == "random" else count * 8),
                            replace=False)
        offsets = np.arange(size)
        candidates = (starts[:, None] + offsets) % len(tour)
        if policy == "model":
            with torch.inference_mode():
                scores = self.head(self.tensor(coords[tour[candidates]])).cpu().numpy()
            explore = count // 4
            order = np.argsort(-scores[explore:], kind="stable") + explore
            candidates = np.concatenate((candidates[:explore], candidates[order]))
        return candidates[:count]

    def solve(self, coords, *, augmentations=1, windows=0, policy="random", seed=0,
              integer=False, seconds=None):
        return self.solve_many(np.asarray(coords)[None], augmentations=augmentations, windows=windows,
                               policy=policy, seed=seed, integer=integer, seconds=seconds)[0]

    @torch.inference_mode()
    def solve_many(self, coords, *, augmentations=1, windows=0, policy="random", seed=0,
                   integer=False, seconds=None):
        coords = np.asarray(coords, dtype=np.float64)
        if coords.ndim != 3 or coords.shape[2] != 2 or coords.shape[1] < 3 or not np.isfinite(coords).all():
            raise ValueError("Expected batches of at least three finite 2-D coordinates")
        if augmentations not in (1, 8) or windows < 0 or policy not in ("random", "model"):
            raise ValueError("Invalid inference configuration")
        if windows and policy == "model" and self.head is None:
            raise ValueError("Model-based selection requires a window head")
        if seconds is not None and (not np.isfinite(seconds) or seconds <= 0):
            raise ValueError("Expected a positive finite time budget")
        started = time.monotonic()
        tours, views = self.construct_many(coords, augmentations, integer)
        per_instance = (time.monotonic() - started) / len(coords)
        return [self._refine(points, tour, int(best_view), windows, policy, seed + index,
                             integer, seconds, per_instance)
                for index, (points, tour, best_view) in enumerate(zip(coords, tours, views))]

    def _refine(self, coords, tour, best_view, windows, policy, seed, integer, seconds, construction_seconds):
        started = time.monotonic()
        initial = float(path_lengths(coords[tour], integer, closed=True))
        rng = np.random.default_rng(seed)
        attempted = accepted = 0
        sizes = tuple(sorted({min(len(tour), size) for size in (32, 64, 128)}))
        while attempted < windows and (seconds is None or construction_seconds + time.monotonic() - started < seconds):
            size = sizes[(attempted // self.window_batch) % len(sizes)]
            count = min(self.window_batch, windows - attempted, len(tour))
            indices = self.windows(coords, tour, size, count, rng, policy)
            cities = tour[indices]
            raw = coords[cities]
            order = self.decode(view(raw, (attempted // self.window_batch) % 8), fixed_end=True)
            proposed = np.take_along_axis(cities, order, axis=1)
            gains = path_lengths(raw, integer) - path_lengths(coords[proposed], integer)
            occupied = np.zeros(len(tour), dtype=bool)
            for index in np.argsort(-gains, kind="stable"):
                positions = indices[index]
                if gains[index] > 1e-10 and not occupied[positions].any():
                    tour[positions] = proposed[index]
                    occupied[positions] = True
                    accepted += 1
            attempted += count
        return validate_tour(rotate_to_zero(tour), len(coords)), {
            "initial_length": initial, "augmentation": best_view,
            "windows": attempted, "accepted_windows": accepted,
            "seconds": construction_seconds + time.monotonic() - started,
        }
