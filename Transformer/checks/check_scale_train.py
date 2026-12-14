"""Check the matched training states, synthetic smoke test and resume behavior."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from tsp_neural.checkpoints import load_checkpoint
from tsp_neural.scale_decoder import ARMS, ScaleDecoder
from train_adapter import D24
from tsp_neural.scale_train import head_loss, load_examples, prefix_batch, train

class ScaleTrainingTests(unittest.TestCase):
    def test_prefix_actions_follow_a_teacher_in_either_direction(self):
        rng = np.random.default_rng(123)
        x = rng.random((10, 1000, 2))
        t = np.array([rng.permutation(1000) for _ in range(10)])
        for phase in range(3):
            points, ids, first, current, previous, y = prefix_batch(x, t, np.arange(10), rng, phase)
            depth = t.shape[1] - ids.shape[1]
            self.assertIn(depth, np.array_split(np.arange(1, 999), 3)[phase])
            self.assertTrue(np.all(points >= 0) and np.all(points <= 1))
            for i, teacher in enumerate(t):
                start = np.where(teacher == first[i])[0][0]
                candidate = ids[i, y[i]]
                valid = False
                for direction in (-1, 1):
                    route = teacher[(start + direction * np.arange(1000)) % 1000]
                    if current[i] == route[depth-1] and candidate == route[depth]:
                        np.testing.assert_array_equal(ids[i], np.sort(route[depth:]))
                        self.assertEqual(previous[i], route[max(0,depth-2)])
                        valid = True
                self.assertTrue(valid)

    def test_dense_and_uniform_examples_train_but_zero_gain_preserves_logits(self):
        raw = torch.tensor([[.1, .2, .3], [1., 2., 3.]])
        delta = torch.tensor([[.2, -.2, .1], [.1, -.1, 0.]], requires_grad=True)
        obj, scores = head_loss(raw, delta, torch.tensor([[1.], [0.]]), torch.tensor([2,1]))
        obj.backward()
        self.assertTrue((delta.grad.abs().sum(1) > 0).all())
        torch.testing.assert_close(scores[1], raw[1])
        torch.testing.assert_close(scores[0], raw[0] + delta.detach()[0])

    def test_npz_validates_integer_permutations(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "training.npz"
            coords = np.arange(12).reshape(1, 6, 2)
            for row in ([0, 1, 2, 3, 4, 4], [0., 1., 2., 3., 4., 5.], [1, 2, 3, 4, 5, 6]):
                np.savez(path, points=coords, tours=[row])
                with self.assertRaises(ValueError):
                    load_examples(path, seed=42)
            np.savez(path, points=coords, tours=[np.arange(6)])
            self.assertEqual(load_examples(path, seed=42)[0].dtype.kind, "f")

    def test_protect_bundled_weights(self):
        with self.assertRaisesRegex(ValueError, "outside the bundled weights"):
            train(D24.parent, D24, 1, 2, 7, "cpu", None, training=None)

    def test_real_d24_checkpoint_round_trip(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rng = np.random.default_rng(98)
        with TemporaryDirectory() as work:
            out = Path(work)
            path = out / "train.npz"
            np.savez(path, points=rng.random((8,12,2)),
                     tours=np.array([rng.permutation(12) for _ in range(8)]))

            def run(folder, n, resume=False, training=path):
                return train(folder, D24, n, 4, 88, "cpu", lambda *a, **k: None,
                             training=training, resume=resume)

            heads = run(out, 3)
            with self.assertRaisesRegex(ValueError, "weights exist"):
                run(out, 3)
            run(out / "partial", 1)
            resumed = run(out / "partial", 3, resume=True)
            with self.assertRaisesRegex(ValueError, "matching data"):
                run(out / "partial", 3, resume=True, training=None)
            self.assertTrue(run(out / "synthetic", 3, training=None)["scale"].is_file())
            before = [load_checkpoint(out/"weights"/f"{arm}-0000.pt")["head"] for arm in ARMS]
            for key in before[0]:
                torch.testing.assert_close(before[0][key], before[1][key])
            for arm in ARMS:
                torch.testing.assert_close(load_checkpoint(heads[arm])["head"],
                                           load_checkpoint(resumed[arm])["head"], rtol=0, atol=0)
                restored = ScaleDecoder.restore(D24, heads[arm])
                self.assertTrue(restored.head.net[-1].weight.count_nonzero())
                self.assertFalse(any(p.requires_grad for p in restored.parameters()))
                self.assertEqual(restored.head.arm, arm)
