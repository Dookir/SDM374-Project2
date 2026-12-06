import unittest

import numpy as np
import torch

from tsp_neural.data import split_key
from tsp_neural.construction import ConstructionSolver
from tsp_neural.construction_train import next_city_loss, prefix_batch
from tsp_neural.geometry import GeometryHead, local_scales
from tsp_neural.model import SIL, WindowHead
from tsp_neural.solver import NeuralSolver, path_lengths
from tsp_neural.train import route_batch


class NeuralTSPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(4)
        cls.solver = NeuralSolver(SIL().eval(), WindowHead().eval(), window_batch=4)
        cls.points = np.random.default_rng(4).random((33, 2))

    def test_construction_and_fixed_endpoints(self):
        points = np.stack([self.points, self.points[::-1]])
        for fixed in (False, True):
            tours = self.solver.decode(points, fixed_end=fixed)
            np.testing.assert_array_equal(np.sort(tours, axis=1), np.tile(np.arange(33), (2, 1)))
            self.assertTrue((tours[:, 0] == 0).all())
            if fixed:
                self.assertTrue((tours[:, -1] == 32).all())

    def test_repair_uses_same_budget_and_never_increases_length(self):
        for policy in ("random", "model"):
            for integer in (False, True):
                tour, stats = self.solver.solve(self.points * 100, windows=9, policy=policy, integer=integer)
                np.testing.assert_array_equal(np.sort(tour), np.arange(33))
                self.assertEqual(tour[0], 0)
                self.assertEqual(stats["windows"], 9)
                self.assertLessEqual(path_lengths(self.points[tour] * 100, integer, closed=True),
                                     stats["initial_length"] + 1e-10)

    def test_train_targets_are_legal_and_splits_ignore_symmetry(self):
        routes = np.arange(33)[None]
        rng = np.random.default_rng(5)
        for size, repair in ((None, False), (32, False), (33, True)):
            coords, goal, current, candidates, label = route_batch(
                self.points[None], routes, rng, 4, size, repair)
            self.assertEqual(coords.shape[0], len(label))
            self.assertFalse((candidates == goal[:, None]).any())
            self.assertFalse((candidates == current[:, None]).any())
            self.assertTrue((label < candidates.shape[1]).all())
        self.assertEqual(split_key(self.points), split_key(13 - 2 * self.points[::-1, ::-1]))

    def test_direct_construction_selects_an_unmodified_view(self):
        official = ConstructionSolver(self.solver.model)
        augmented = ConstructionSolver(self.solver.model, GeometryHead().eval())
        # Include coincident coordinates and original coordinates outside [0, 1].
        points = self.points[:11] * 10
        points[1] = points[0]
        for integer in (False, True):
            expected, expected_info = official.solve_many(points[None], integer=integer, include_views=True)[0]
            tour, info = augmented.solve_many(points[None], integer=integer, include_views=True)[0]
            self.assertEqual(expected_info["view_tours"], info["view_tours"])
            np.testing.assert_array_equal(tour, expected)
            np.testing.assert_array_equal(tour, info["view_tours"][info["augmentation"]])
            self.assertEqual(info["initial_length"], min(info["view_lengths"]))
            self.assertEqual(info["windows"], 0)

    def test_geometry_is_finite_and_uses_eighth_neighbor(self):
        points = np.array([[[x, 0] for x in range(10)]], dtype=np.float32)
        scale = local_scales(points)
        self.assertEqual(scale[0, 0], 8)
        self.assertEqual(scale[0, 5], 4)
        head = GeometryHead()
        start = torch.tensor([0])
        scores = head(torch.zeros(1, 10, 2), torch.zeros(1, 10), start, start, start,
                      torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]]))
        self.assertTrue(torch.equal(scores, torch.zeros(1, 9)))

    def test_full_tour_training_updates_only_geometry(self):
        model = SIL().eval()
        head = GeometryHead()
        points = np.stack([self.points[:12]] * 4).astype(np.float32)
        scales = local_scales(points).astype(np.float32)
        tours = np.tile(np.arange(12), (4, 1))
        rng = np.random.default_rng(3742026)
        for phase in range(3):
            batch = prefix_batch(points, scales, tours, rng, 4, phase, num_uniform=2)
            _, _, start, previous, current, candidates, label = batch
            self.assertTrue((candidates != start[:, None]).all())
            self.assertTrue((candidates != current[:, None]).all())
            self.assertTrue((candidates != previous[:, None]).all())
            self.assertTrue((label < candidates.shape[1]).all())
            loss = next_city_loss(model, head, batch, torch.device("cpu"), False)
            loss.backward()
        self.assertGreater(head.layers[-1].weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(param.grad is None for param in model.parameters()))


if __name__ == "__main__":
    unittest.main()
