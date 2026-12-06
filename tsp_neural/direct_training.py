"""Matched teacher-prefix and closed-tour training for direct construction."""
import time

import numpy as np
import torch
from torch.nn import functional as F

from .direct_decode import SQUARE, autocast, transformed
from .direct_sil import sil_policy_loss
from .model import load_checkpoint
from .solver import synchronize
from .train import save_checkpoint


def teacher_state(points, teachers, rng, size, phase, *, fused):
    split = 16000
    indices = rng.permutation(np.r_[rng.integers(0, split, size // 2),
                                  rng.integers(split, len(points), size // 2)])
    count = points.shape[1]
    depth = int(rng.choice(np.array_split(np.arange(1, count - 1), 3)[phase]))
    positions = rng.integers(0, count, size=(size, 1))
    directions = rng.choice([-1, 1], size=(size, 1))
    tours = np.take_along_axis(teachers[indices], (positions + directions * np.arange(count)) % count, axis=1)
    raw = points[indices]
    view_ids = rng.integers(0, 8, size=size)
    inputs = raw.copy()
    if not fused:
        for index in range(8):
            use = view_ids == index
            if use.any():
                inputs[use] = transformed(raw[use], SQUARE, index)
    available = np.sort(tours[:, depth:], axis=1)
    labels = (available == tours[:, depth, None]).argmax(axis=1)
    return raw, (inputs, available, tours[:, 0], tours[:, depth - 1], tours[:, max(0, depth - 2)], labels)


class Training:
    def __init__(self, model, train_data, variant, *, microbatch=8, seed=3742027):
        self.model = model
        self.variant = variant
        self.points, self.teachers = train_data
        self.device = next(model.parameters()).device
        self.amp = not variant.startswith("lehd-")
        self.microbatch = microbatch
        self.rng = np.random.default_rng(seed)
        self.rollout_rng = np.random.default_rng(seed + 1)
        self.generator = torch.Generator(device=self.device).manual_seed(seed + 1)
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        lr = 1e-4 if variant.startswith("pointer-") else 1e-5
        self.optimizer = torch.optim.AdamW(self.parameters, lr=lr)
        self.reached = 0
        self.covered = 0
        self.sampled = 0
        self.training_seconds = 0.0

    def ce(self, step, micro):
        accumulation = 64 // self.microbatch
        phase = ((step - 1) * accumulation + micro) % 3
        fused = self.variant.startswith("lehd-") and micro % 2 == (step % 2)
        raw, state = teacher_state(self.points, self.teachers, self.rng, self.microbatch, phase, fused=fused)
        points, available, start, current, previous, labels = (
            torch.as_tensor(value, device=self.device, dtype=torch.float32 if i == 0 else torch.long)
            for i, value in enumerate(state)
        )
        build = getattr(self.model, "build_neighbors", None)
        table = build(torch.as_tensor(raw, device=self.device)) if build else None
        cache = self.model.prepare(points) if table is None else self.model.prepare(points, neighbors=table)
        scores = self.model.logits(cache, available, start, current, previous, fused=fused).float()
        target = scores.gather(1, labels[:, None])[:, 0]
        covered = torch.isfinite(target)
        # Retain the batch denominator so an out-of-shortlist label contributes zero gradient.
        loss = (scores.logsumexp(dim=1) - torch.where(covered, target, scores.logsumexp(dim=1)))
        return loss.sum() / 64, covered.sum()

    def policy(self, step):
        rng = self.rollout_rng
        index = int(rng.integers(0, 16000) if step % 2 else rng.integers(16000, len(self.points)))
        raw = self.points[index:index + 1]
        points = torch.as_tensor(transformed(raw, SQUARE, int(rng.integers(0, 8))),
                                 dtype=torch.float32, device=self.device)
        return sil_policy_loss(self.model, points, raw_points=torch.as_tensor(raw, device=self.device),
                               generator=self.generator)

    def update(self):
        self.model.train()
        step = self.reached + 1
        self.optimizer.zero_grad(set_to_none=True)
        covered = torch.zeros((), dtype=torch.long, device=self.device)
        objective = torch.zeros((), device=self.device)
        for micro in range(64 // self.microbatch):
            with autocast(self.device, self.amp):
                ce, in_shortlist = self.ce(step, micro)
            ce.backward()
            covered += in_shortlist
            objective += ce.detach()
        metrics = {}
        if self.variant == "sil-policy":
            with autocast(self.device, self.amp):
                policy_loss, metrics = self.policy(step)
            policy_loss.backward()
            self.sampled += metrics["sampled_tours"]
            metrics["policy_loss"] = policy_loss.item()
        torch.nn.utils.clip_grad_norm_(self.parameters, 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.reached = step
        self.covered += int(covered.item())
        return dict(cross_entropy=objective.item(), **metrics)

    def probe(self, updates=4):
        self.update()
        synchronize(self.device)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        start = time.monotonic()
        for _ in range(updates):
            loss = self.update()
        synchronize(self.device)
        return dict(seconds_per_update=(time.monotonic() - start) / updates, **loss,
                    peak_mib=torch.cuda.max_memory_allocated(self.device) / 2**20 if self.device.type == "cuda" else None)

    def restore(self, state, *, restart=False):
        self.model.load_state_dict(state["model"])
        if not restart:
            self.optimizer.load_state_dict(state["optimizer"])
            self.reached = state["step"]
            self.rng.bit_generator.state = state["rng"]
            self.rollout_rng.bit_generator.state = state["rollout_rng"]
            self.generator.set_state(state["generator"])
            self.covered = state["covered"]
            self.sampled = state["sampled"]
            self.training_seconds = state["training_seconds"]

    def save(self, path, signature):
        save_checkpoint(path, model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                        step=self.reached, rng=self.rng.bit_generator.state, generator=self.generator.get_state(),
                        rollout_rng=self.rollout_rng.bit_generator.state, covered=self.covered, sampled=self.sampled,
                        training_seconds=self.training_seconds, signature=signature)

    def run(self, folder, target, signature):
        folder.mkdir(parents=True, exist_ok=True)
        latest = folder / "latest.pt"
        if latest.exists():
            state = load_checkpoint(latest)
            if state["signature"] != signature:
                raise ValueError(f"Training inputs changed for {folder}")
            self.restore(state)
        interval = max(1, min(100, target // 10))
        keep = {max(1, target // 2), target}
        start = time.monotonic()
        for step in range(self.reached + 1, target + 1):
            loss = self.update()
            if step in keep or step % interval == 0:
                now = time.monotonic()
                self.training_seconds += now - start
                start = now
                if step in keep:
                    self.save(folder / f"step-{step:06d}.pt", signature)
                self.save(latest, signature)
                print(dict(variant=self.variant, step=step, target=target, seconds=self.training_seconds,
                           teacher_states=step * 64, covered=self.covered, total_sampled_tours=self.sampled, **loss),
                      flush=True)
