"""Small, offline checks of the real D24 backbone and its paired score heads."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from tsp_neural.checkpoints import load_checkpoint
from tsp_neural.closing_decode import replay
from tsp_neural.deep_decoder import DeepDecoder
from tsp_neural.scale_decoder import ScoreHead, neighborhood
from tsp_neural.scale_train import load_examples
from tsp_neural.strategy import (
    SCALE_PATH, StrategyDecoder, StrategyHead, teacher_weights, train_strategies,
)
from tsp_neural.tour_geometry import normalize, view


BACKBONE = Path(__file__).resolve().parents[1] / "weights" / "D24_W128_step60000.pt"


class StrategyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.work = Path(temp.name)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.points, cls.tours = load_examples(None, 1)
        cls.progress = []
        cls.options = dict(batch=8, seed=7, notify=lambda event, **d: cls.progress.append((event, d)))
        cls.paths = train_strategies(cls.points, cls.tours, BACKBONE, cls.work / "full", "cpu",
                                     steps=7, **cls.options)

    def test_soft_assignments_use_the_teacher_edge(self):
        features = torch.zeros(4, 2, 16)
        features[:, :, 13] = 1
        features[0, 1, 8] = 1   # all local neighbors live
        features[1, 1, 3] = 4   # large change in local scale
        features[2, 1, 13] = .01  # close to the end
        features[3, 1, 6] = 1   # straight ahead
        weights = teacher_weights(features, torch.ones(4, dtype=torch.long))
        self.assertEqual(weights.argmax(1).tolist(), [0, 1, 2, 3])
        torch.testing.assert_close(weights.sum(1), torch.ones(4))
        self.assertTrue((weights > 0).all())
        alternate = teacher_weights(features, torch.zeros(4, dtype=torch.long))
        torch.testing.assert_close(alternate, torch.full_like(weights, .25))

    def test_initial_scale_equivalence_and_learned_strategy_effect(self):
        rng = torch.Generator().manual_seed(12)
        hidden = torch.randn(2, 6, 128, generator=rng)
        features = torch.rand(2, 6, 16, generator=rng)
        codes = torch.arange(4).expand(2, -1)
        scale = ScoreHead("scale")
        scale.load_state_dict(load_checkpoint(SCALE_PATH)["head"])
        warm = StrategyHead.warm_start()(hidden, features, codes)
        torch.testing.assert_close(warm, scale(hidden, features)[:, None].expand_as(warm))
        single = StrategyDecoder.restore(BACKBONE, self.paths["single"])
        multi = StrategyDecoder.restore(BACKBONE, self.paths["multi"])
        self.assertEqual([p.shape for p in single.head.parameters()],
                         [p.shape for p in multi.head.parameters()])
        for decoder in (single, multi):
            self.assertFalse(any(p.requires_grad for p in decoder.parameters()))
        control = single.head(hidden, features, codes)
        torch.testing.assert_close(control, control[:, :1].expand_as(control))
        # Log-softmax removes candidate-independent score shifts.
        learned = multi.head(hidden, features, codes).log_softmax(-1)
        for i in range(4):
            for j in range(i):
                self.assertGreater((learned[:, i] - learned[:, j]).abs().max().item(), 1e-6)

    def test_real_views_preserve_committed_edges_and_code_order(self):
        model = StrategyDecoder.restore(BACKBONE, self.paths["multi"])
        frames = np.stack([normalize(view(self.points[0], k)) for k in range(8)])
        codes = [3, 0, 2, 1, 0, 2, 1, 3]
        calls = []
        hook = model.head.register_forward_pre_hook(
            lambda module, inputs: calls.append(inputs[2].flatten().tolist()))
        actions = model.construct_with_codes(frames, codes)
        hook.remove()
        self.assertEqual(calls, [codes] * (frames.shape[1] - 2))
        self.assertEqual(actions.shape, (8, frames.shape[1], 2))
        for trace in actions:
            self.assertEqual(replay(trace, len(trace)), trace[:, 0].tolist())
            np.testing.assert_array_equal(trace[:, 1], np.roll(trace[:, 0], -1))
        np.testing.assert_array_equal(model.construct(frames),
                                      model.construct_with_codes(frames, [0] * 8))
        for invalid in ([0] * 7, [4] * 8, [-1] * 8, [1.5] * 8):
            with self.assertRaises(ValueError):
                model.construct_with_codes(frames, invalid)

    def test_zero_gain_falls_back_to_d24(self):
        frames = np.array([[(x / 2, y / 2) for x in range(3) for y in range(3)]] * 4)
        self.assertFalse(neighborhood(torch.tensor(frames).float()).gain.any())
        base = DeepDecoder(BACKBONE, 24, 128).construct(frames)
        model = StrategyDecoder.restore(BACKBONE, self.paths["multi"])
        np.testing.assert_array_equal(model.construct_with_codes(frames, range(4)), base)

    def test_resume_matches_uninterrupted_and_rejects_changed_data(self):
        self.assertEqual(self.progress[0][0], "strategy_train")
        initial = self.progress[0][1]["loss"]
        self.assertAlmostEqual(initial["single"], initial["multi"], places=5)
        out = self.work / "resumed"
        for steps in (3, 7):
            paths = train_strategies(self.points, self.tours, BACKBONE, out, "cpu",
                                     steps=steps, **self.options)
            self.assertEqual(self.progress[-1][1]["step"], steps)
        for arm, path in paths.items():
            actual = load_checkpoint(path)
            expected = load_checkpoint(self.paths[arm])
            self.assertEqual(actual["step"], 7)
            for key, tensor in actual["head"].items():
                self.assertTrue(torch.equal(tensor, expected["head"][key]))
        with self.assertRaisesRegex(ValueError, "Resume"):
            train_strategies(self.points + .1, self.tours, BACKBONE, out, "cpu",
                             steps=8, **self.options)
        with self.assertRaisesRegex(ValueError, "zero-based"):
            train_strategies(self.points, self.tours + 1, BACKBONE, out, "cpu",
                             steps=8, **self.options)


if __name__ == "__main__":
    unittest.main()
