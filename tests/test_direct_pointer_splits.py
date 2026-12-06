import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tsp_neural.direct_pointer import DirectPointer
from tsp_neural.direct_splits import add_coordinates, orbit_key, verify_manifest
from tsp_neural.construction_data import sha256


class DirectPointerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_logits_follow_candidate_ids_and_train_both_encoders(self):
        points = torch.rand(2, 79, 2)
        points[:, 1] = points[:, 0]
        start = torch.zeros(2, dtype=torch.long)
        now = torch.tensor([2, 3])
        available = torch.tensor([[1, 78, 70, 4], [5, 77, 69, 1]])
        for regions in [0, 16]:
            model = DirectPointer(regions=regions, width=32)
            cache = model.prepare(points)
            logits = model.logits(cache, available, start, now, start)
            perm = torch.tensor([3, 0, 2, 1])
            permuted = model.logits(cache, available[:, perm], start, now, start)
            torch.testing.assert_close(permuted, logits[:, perm])
            torch.nn.functional.cross_entropy(logits, torch.tensor([2, 1])).backward()
            self.assertTrue(torch.isfinite(logits).all())
            self.assertGreater(model.city[0].weight.grad.abs().sum().item(), 0)
            if regions:
                self.assertGreater(model.region_queries.grad.abs().sum().item(), 0)

    def test_fused_logits_and_duplicate_coordinates(self):
        points = torch.rand(2, 8, 13, 2)
        points[1] = 0
        model = DirectPointer(width=16).eval()
        start = torch.zeros(2, dtype=torch.long)
        available = torch.tensor([[2, 5, 8], [1, 7, 10]])
        with torch.no_grad():
            fused = model.logits(model.prepare(points), available, start, start, start, fused=True)
            separate = [model.logits(model.prepare(points[:, i]), available, start, start, start)
                        for i in range(8)]
        torch.testing.assert_close(fused, torch.stack(separate).sum(0))
        self.assertTrue(torch.isfinite(fused).all())


class SplitTests(unittest.TestCase):
    def test_mixed_legacy_files_and_symmetry(self):
        x = np.random.default_rng(1).random((1000, 2))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            np.savez(root / "graph.npz", points=x)
            np.savez(root / "graphs.npz", coords=np.stack([x[::-1], 1 - x[:, ::-1]]))
            np.savez(root / "rotated.npz", points=(x @ np.array([[1., 1.], [-1., 1.]])) / np.sqrt(2))
            np.savez(root / "small.npz", points=x[:50])
            seen = set()
            self.assertEqual(add_coordinates(sorted(root.glob("*.npz")), seen), 3)
            self.assertEqual(seen, {orbit_key(x)})

    def test_manifest_detects_changed_source_or_heldout(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            split = root / "holdout-iridia.txt"
            source = root / "input.txt"
            split.write_text("a")
            source.write_text("b")
            manifest = {"splits": {"holdout-iridia": {"sha256": sha256(split)}},
                        "source_sha256": {str(source): sha256(source)}}
            verify_manifest(root, manifest)
            source.write_text("changed")
            with self.assertRaises(ValueError):
                verify_manifest(root, manifest)
            source.write_text("b")
            split.write_text("changed")
            with self.assertRaises(ValueError):
                verify_manifest(root, manifest)
