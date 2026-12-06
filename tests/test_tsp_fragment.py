import unittest

import numpy as np
import torch

from tsp_neural.fragment import FragmentModel, _geometry, _initial_geometry, _join, _options, _pair_features


class FragmentTests(unittest.TestCase):
    @staticmethod
    def verify(trace):
        n = len(trace)
        component = np.arange(n)
        degrees = np.zeros(n, dtype=np.int32)
        for step, (a, b) in enumerate(trace):
            if a == b or degrees[a] >= 2 or degrees[b] >= 2:
                raise AssertionError("Invalid endpoint")
            if step == n - 1:
                if component[a] != component[b] or len(set(component)) != 1:
                    raise AssertionError("Final edge must close a Hamiltonian path")
            else:
                if component[a] == component[b]:
                    raise AssertionError("Premature cycle")
                component[component == component[b]] = component[a]
            degrees[[a, b]] += 1
        np.testing.assert_array_equal(degrees, np.full(n, 2))

    def test_path_length_and_extent_include_interior_cities(self):
        p = np.array([[0, 0], [0, 4], [1, 4], [1, 0], [2, 0]], dtype=np.float32)
        dist, _ = _geometry(p)
        mate = np.arange(5)
        sizes = np.ones(5, dtype=np.int32)
        geom = _initial_geometry(p)
        for a, b in [(0, 1), (2, 3), (1, 2)]:
            _join(mate, sizes, geom, dist, a, b)
        np.testing.assert_allclose(geom[[0, 3]], [[9, 0, 0, 1, 4], [9, 0, 0, 1, 4]])
        f = _pair_features(p, dist, mate, sizes, geom, np.array([3]), np.array([4]))
        np.testing.assert_allclose(f[0, -2:], np.log1p(np.array([9, np.sqrt(17)]) * np.sqrt(5)), rtol=1e-6)

    def test_equal_lengths_and_small_cases(self):
        model = FragmentModel(width=16, k=4)
        for n in (3, 33):
            xy = np.zeros((2, n, 2))
            for shortest in (True, False):
                traced = model.construct(xy, shortest=shortest)
                for tour in traced:
                    self.verify(tour)
                np.testing.assert_array_equal(traced[0], traced[1])

    def test_dynamic_shortlist_expands_through_unavailable_points(self):
        p = np.column_stack((np.arange(112), np.zeros(112)))
        rank = _geometry(p)[1]
        mate = np.arange(112)
        # [0,...,79] is one partial path; all its interior points are unavailable.
        mate[1:79] = -1
        mate[0], mate[79] = 79, 0
        i, j = _options(mate, rank, 2, 33)
        edges = set(zip(i, j))
        self.assertIn((0, 80), edges)
        self.assertIn((0, 81), edges)
        self.assertNotIn((0, 79), edges)
        # With five singletons and the same path, the six remaining components use all pairs.
        i, j = _options(mate[:85], _geometry(p[:85])[1], 2, 6)
        self.assertEqual(len(i), 20)

    def test_shortest_legal_and_teacher_training(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(370)
        pts = rng.normal(size=(3, 43, 2)).astype(np.float32)
        teacher = np.stack([rng.permutation(43) for _ in pts]); model = FragmentModel(width=16)
        loss = model.teacher_loss(pts, teacher, rng=rng, components=[2, 32, 43]); loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for layer in (model.edge_key, model.messages[0][0]):
            self.assertGreater(float(layer.weight.grad.abs().sum()), 0.)
        self.assertTrue(torch.isfinite(model.dynamic.grad).all())
        for p, trace in zip(pts, model.construct(pts, shortest=True)):
            self.verify(trace)
            d = _geometry(p)[0]; np.fill_diagonal(d, np.inf)
            self.assertAlmostEqual(float(d[tuple(trace[0])]), float(d.min()), places=5)
        for trace in model.construct(pts):
            self.verify(trace)


if __name__ == '__main__':
    unittest.main()
