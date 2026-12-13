"""Check local features, immutable decoding and parity with the frozen D24."""
from pathlib import Path
import unittest

import numpy as np
import torch
from torch import nn

from tsp_neural.closing_decode import ClosingSolver, certify_output
from tsp_neural.deep_decoder import DeepDecoder, deep_weights_path
from tsp_neural.scale_decoder import ARMS, BASE, FEATURES, ScaleDecoder, ScoreHead, geometry, neighborhood


ASSETS = Path(__file__).resolve().parents[1] / "checkpoints/tsp-neural-research/deep"
D24 = deep_weights_path(ASSETS, BASE)


def grid_and_cluster():
    axis = torch.linspace(0, 1, 4)
    grid = torch.cartesian_prod(axis, axis)
    cluster = grid.clone()
    cluster[1:-1] = 0.5 + (cluster[1:-1] - 0.5) * .04
    return torch.stack([grid, cluster])


class TraceDecoder(DeepDecoder):
    """Send each row down a different prefix without requiring a checkpoint."""
    def __init__(self):
        nn.Module.__init__(self)
        self.anchor = nn.Parameter(torch.zeros(1))
        self.states = []

    def prepare(self, points):
        return points

    def logits(self, cache, available, start, current, previous, *, fused=False):
        self.states.append((previous.tolist(), current.tolist(), available.tolist()))
        return torch.stack([-available[0], available[1]])


class ScaleDecoderTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_per_prefix_live_fractions_match_full_distance_order(self):
        coords = np.random.default_rng(514).random((45, 2))
        points = torch.from_numpy(np.stack([coords, coords]))
        available = torch.tensor([[2, 7, 6, 4, 30, 42], [2, 7, 9, 8, 11, 13]])
        context = neighborhood(points)
        start = torch.zeros(2, dtype=torch.long)
        features = geometry(points, context, available, start, start + 1, start)
        d = np.linalg.norm(coords[:, None] - coords[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        nearest = d.argsort(axis=1)
        np.testing.assert_allclose(context.radius[0], np.sort(d, axis=1)[:, 7])
        for i, live in enumerate(available.numpy()):
            for j, k in enumerate((8, 32)):
                ratios = np.isin(nearest[:, :k], live).mean(1)
                np.testing.assert_allclose(features[i, :, 8+j], ratios[live])
                np.testing.assert_allclose(features[i, :, 10+j], ratios[1])
        np.testing.assert_allclose(features[:, :, 13], 6 / 45)

    def test_short_duplicate_graphs_keep_distinct_ids_and_finite_features(self):
        for n in (3, 5, 7):
            points = torch.zeros(2, n, 2)
            points[1, -1, 0] = 1.
            context = neighborhood(points)
            self.assertEqual(context.neighbors.shape, (2, n, n-1))
            self.assertFalse((context.neighbors == torch.arange(n)[None, :, None]).any())
            start = torch.zeros(2, dtype=torch.long)
            live = torch.arange(1, n).expand(2, -1)
            f = geometry(points, context, live, start, start, start)
            self.assertEqual(f.shape, (2, n-1, FEATURES))
            self.assertTrue(f.isfinite().all())
            self.assertTrue((f[:, :, 6:8] == 0).all())
            np.testing.assert_allclose(f[:, :, 8:10], (n-2)/(n-1))
            np.testing.assert_allclose(f[:, :, 10:12], 1.)

    def test_direction_depends_on_actual_incoming_edge(self):
        cloud = torch.tensor([[0., 0.], [0., .5], [1., .5], [.5, .5], [.75, .5]])
        points = cloud[None].expand(2, -1, -1)
        f = geometry(points, neighborhood(points), torch.tensor([[4], [4]]),
                     torch.tensor([0, 0]), torch.tensor([3, 3]), torch.tensor([1, 2]))
        self.assertEqual(f[:, 0, 6].tolist(), [1., -1.])

    def test_rotations_and_reflections_preserve_geometry(self):
        p = torch.rand((1, 40, 2), dtype=torch.float64, generator=torch.Generator().manual_seed(54))
        points = torch.cat([p, torch.stack([1-p[..., 1], p[..., 0]], -1), 1-p.flip(-1)])
        start = torch.zeros(3, dtype=torch.long)
        f = geometry(points, neighborhood(points), torch.arange(3, 40).expand(3, -1),
                     start, start + 2, start + 1)
        torch.testing.assert_close(f[1:], f[:1].expand_as(f[1:]))

    def test_equal_extent_but_different_local_densities_gate_each_row(self):
        points = grid_and_cluster()
        context = neighborhood(points)
        self.assertEqual(context.gain[:, 0].tolist(), [0., 1.])
        for arm in ARMS:
            head = ScoreHead(arm)
            hidden = torch.ones((2, 3, 128))
            features = torch.ones((2, 3, FEATURES))
            residual = head(hidden, features)
            self.assertTrue((residual == 0).all())
            residual.sum().backward()
            self.assertGreater(head.net[-1].bias.grad.abs().item(), 0)
            with torch.no_grad():
                head.net[-1].bias.fill_(20.)
            self.assertTrue((head(hidden, features).abs() <= 2).all())

    def test_previous_city_is_per_trajectory_and_all_edges_are_permanent(self):
        decoder = TraceDecoder()
        actions = decoder.construct(torch.zeros(2, 6, 2))
        tours = np.array([[0, 1, 2, 3, 4, 5], [0, 5, 4, 3, 2, 1]])
        np.testing.assert_array_equal(actions[:, :, 0], tours)
        np.testing.assert_array_equal(actions[:, :, 1], np.roll(tours, -1, axis=1))
        self.assertEqual(len(decoder.states), 4)
        for index, (previous, current, available) in enumerate(decoder.states):
            self.assertEqual(previous, tours[:, max(0, index-1)].tolist())
            self.assertEqual(current, tours[:, index].tolist())
            self.assertEqual(available, np.sort(tours[:, index+1:], axis=1).tolist())

    @unittest.skipUnless(D24.is_file(), "Local public D24 checkpoint is optional")
    @torch.inference_mode()
    def test_real_d24_matches_all_eight_traces_and_zero_gain_protects_uniform_rows(self):
        points = grid_and_cluster()
        coords = points.double().numpy()
        baseline = DeepDecoder(D24, 24, 128)
        expected = ClosingSolver(baseline).solve_many(coords, mode="square", include_views=True)
        model = ScaleDecoder(D24, ScoreHead("scale"))
        actual = ClosingSolver(model).solve_many(coords, mode="square", include_views=True)
        for cloud, ref, result in zip(coords, expected, actual):
            self.assertEqual(ref["view_actions"], result["view_actions"])
            self.assertEqual(ref["tour"], result["tour"])
            certify_output(cloud, result, 8, "euclidean")
        self.assertIsNone(model.prepare(points[:1])[1])
        model.head.net[-1].bias.fill_(1.)
        remaining = torch.arange(1, 16).expand(2, -1)
        start = torch.zeros(2, dtype=torch.long)
        logits = baseline.logits(baseline.prepare(points), remaining, start, start, start)
        modified = model.logits(model.prepare(points), remaining, start, start, start)
        self.assertTrue(torch.equal(logits[0], modified[0]))
        self.assertTrue((modified[1] > logits[1]).all())


if __name__ == "__main__":
    unittest.main()
