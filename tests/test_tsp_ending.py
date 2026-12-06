import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from tsp_neural.ending import ANCHOR, TWO_END, EndingModel, _branch_labels, teacher_loss, train_ending
from tsp_neural.gate_training import _paired_completions, train_gate
from tsp_neural.model import load_checkpoint
from tsp_neural.train import save_checkpoint


class TinyPolicy(nn.Module):
    def __init__(self, repo, checkpoint, unfreeze_blocks=0):
        super().__init__()
        self.backbone = nn.Linear(2, 1)

    def prepare(self, points):
        return SimpleNamespace(points=points)

    def logits(self, cache, available, target, current, previous):
        points = cache.points
        rows = torch.arange(len(points))
        nodes = points[rows[:, None], available]
        return -(nodes - points[rows, current][:, None]).norm(dim=-1) * 2 - (
            nodes - points[rows, target][:, None]).norm(dim=-1) * .1


def replay(trace):
    n = len(trace)
    successors = {}
    predecessors = set()
    undirected = set()
    for step, (a, b) in enumerate(trace.tolist()):
        assert a != b and a not in successors and b not in predecessors
        edge = tuple(sorted((a, b)))
        assert edge not in undirected
        undirected.add(edge)
        successors[a] = b
        predecessors.add(b)
        node = b
        while node in successors and node != a:
            node = successors[node]
        assert (node == a) == (step == n-1)
    route = [0]
    for _ in range(n-1):
        route.append(successors[route[-1]])
    assert len(set(route)) == n and successors[route[-1]] == 0
    return route


class EndingTests(unittest.TestCase):
    def setUp(self):
        self.patched = patch("tsp_neural.ending.DirectLEHD", TinyPolicy)
        self.patched.start()
        self.addCleanup(self.patched.stop)
        self.rng = np.random.default_rng(29)
        self.coords = self.rng.random((8, 13, 2)).astype(np.float32)
        self.tours = np.stack([self.rng.permutation(13) for _ in self.coords])

    def model(self, variant):
        torch.manual_seed(29)
        return EndingModel(None, None, variant)

    def test_all_constructors_emit_immutable_directed_hamiltonian_traces(self):
        self.coords[:, 1] = self.coords[:, 4]
        for variant in (*ANCHOR, *TWO_END):
            model = self.model(variant)
            traces = model.construct(self.coords)
            self.assertEqual(traces.shape, (8, 13, 2))
            for i, edges in enumerate(traces):
                tour = replay(edges)
                if variant in ANCHOR:
                    expected = 1 + np.linalg.norm(self.coords[i, 1:] - self.coords[i, 0], axis=1).argmin()
                    self.assertEqual(edges[0].tolist(), [expected, 0])
                    self.assertEqual(tour[-1], expected)

    def test_indistinguishable_candidate_labels_and_shared_order(self):
        points = torch.from_numpy(self.coords)
        tours = torch.from_numpy(self.tours)
        for variant in (ANCHOR[1], TWO_END[2]):
            model = self.model(variant)
            loss = teacher_loss(model, points, tours, 4)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                for p in model.heads["city"].parameters()))
            self.assertTrue(all(p.grad is None for p in model.lehd.parameters()))
        model = self.model(TWO_END[2])
        features, diff = _branch_labels(model, points, remaining=7)
        self.assertEqual(features.shape, (8, 2, 6))
        self.assertTrue(torch.isfinite(diff).all())
        with torch.no_grad():
            model.heads["side"][-1].weight.normal_()
        torch.testing.assert_close(model.gate_logit(features.flip((1,))), -model.gate_logit(features))

    def test_trainer_smoke_and_resume(self):
        for variant in (ANCHOR[1], TWO_END[2]):
            with tempfile.TemporaryDirectory() as tmp:
                model = self.model(variant)
                kwargs = dict(steps=2, batch_size=4, uniform_count=4, gate_states=4, gate_batch=2)
                paths = train_ending(model, (self.coords, self.tours), Path(tmp), **kwargs)
                self.assertEqual(sorted(paths), [0, 2])
                final = model.construct(self.coords)
                other = self.model(variant)
                self.assertEqual(train_ending(other, (self.coords, self.tours), Path(tmp), **kwargs), paths)
                np.testing.assert_array_equal(other.construct(self.coords), final)
                control = self.model(ANCHOR[0] if variant == ANCHOR[1] else TWO_END[1]).load_heads(paths[2])
                for trace in control.construct(self.coords):
                    replay(trace)

    def test_late_gate_keeps_the_fixed_right_prefix(self):
        torch.manual_seed(29)
        late = EndingModel(None, None, TWO_END[2], gate_remaining=4)
        fixed = self.model(TWO_END[0])
        with torch.no_grad():
            late.heads["side"][-1].weight.normal_()
        with patch.object(late, "side_choices", wraps=late.side_choices) as gate:
            actions = late.construct(self.coords)
        self.assertEqual(gate.call_count, 3)
        np.testing.assert_array_equal(actions[:, :8], fixed.construct(self.coords)[:, :8])
        for trace in actions:
            replay(trace)

    def test_gate_labels_measure_both_forced_complete_tours(self):
        model = self.model(TWO_END[2])
        with torch.no_grad():
            model.heads["side"][-1].weight.normal_()
        original = self.coords.astype(np.float64) * np.array([4., 7.])
        remaining = 5
        depth = self.coords.shape[1] - remaining - 1
        features, lengths = _paired_completions(model, torch.from_numpy(self.coords),
                                                torch.from_numpy(original), remaining)
        base_gate = model.gate_logit
        self.assertEqual(features.shape, (len(self.coords), 2, 6))
        for branch in (0, 1):
            calls = 0

            def force_one_step(features):
                nonlocal calls
                calls += 1
                if calls == depth:
                    return features.new_full((len(features),), 1 if branch == 0 else -1)
                return base_gate(features)

            with patch.object(model, "gate_logit", side_effect=force_one_step):
                edges = model.construct(self.coords)
            coords = original[np.arange(len(edges))[:, None, None], edges]
            expected = np.linalg.norm(coords[:, :, 0] - coords[:, :, 1], axis=2).sum(1)
            np.testing.assert_allclose(lengths[:, branch].numpy(), expected)

    def test_gate_training_preserves_city_and_resumes(self):
        model = self.model(TWO_END[2])
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "old.pt", Path(tmp) / "gate.pt"
            save_checkpoint(source, family="a2", heads=model.heads.state_dict(), step=500, teacher_states=8000)
            phases = ((2, 3), (4, 5), (6, 7), (8, 11))
            kwargs = dict(source_checkpoint=source, data_digest="synthetic", states_per_phase=2,
                          batch_size=2, uniform_count=4)
            with patch("tsp_neural.gate_training.REMAINING_PHASES", phases):
                self.assertEqual(train_gate(model, self.coords, output, **kwargs), output)
                saved = load_checkpoint(output)
                self.assertEqual(sum(g["samples"] for g in saved["gate"].values()), 8)
                for key, tensor in load_checkpoint(source)["heads"].items():
                    if not key.startswith("side."):
                        torch.testing.assert_close(saved["heads"][key], tensor, atol=0, rtol=0)
                routes = model.construct(self.coords)
                rebuilt = self.model(TWO_END[2])
                self.assertEqual(train_gate(rebuilt, self.coords, output, **kwargs), output)
                np.testing.assert_array_equal(rebuilt.construct(self.coords), routes)
