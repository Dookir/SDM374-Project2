"""Coordinate transforms and distance rules shared by the tour constructors."""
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


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
