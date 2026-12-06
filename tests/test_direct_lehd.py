import unittest

import torch

from tsp_neural.direct_lehd import LEHDCache, neighbor_table, neighborhood_features


class NeighborhoodTests(unittest.TestCase):
    def test_equal_coordinates_and_equal_distances_break_ties_by_city_id(self):
        points = torch.tensor([[[0., 0.], [1., 0.], [0., 0.], [-1., 0.]]])
        expected = [[2, 1, 3], [0, 2, 3], [0, 1, 3], [0, 2, 1]]
        self.assertEqual(neighbor_table(points)[0].tolist(), expected)
        self.assertEqual(neighbor_table(points.flip(-1).neg())[0].tolist(), expected)

    def test_occupancy_keeps_available_cities_outside_the_shortlist(self):
        x = torch.arange(40, dtype=torch.float32)
        points = torch.stack((x, torch.zeros_like(x)), dim=1)[None].repeat(2, 1, 1)
        table = neighbor_table(points)
        available = torch.tensor([[1, 2, 3, 39], [1, 35, 36, 39]])
        candidates = torch.tensor([[1, 39], [1, 39]])
        current = torch.tensor([0, 38])
        features = neighborhood_features(LEHDCache(points, table), available, current, candidates)
        for row, live_ids in enumerate(available.tolist()):
            for column, candidate in enumerate(candidates[row].tolist()):
                expected = []
                for city in (current[row].item(), candidate):
                    for k in (8, 32):
                        ids = table[row, city, :k].tolist()
                        expected.append(len(set(ids) & set(live_ids)) / k)
                expected.append(len(live_ids) / points.size(1))
                torch.testing.assert_close(features[row, column], torch.tensor(expected))
        control = neighborhood_features(LEHDCache(points, None), available, current, candidates)
        self.assertEqual(control[:, :, :4].count_nonzero().item(), 0)
        torch.testing.assert_close(control[:, :, 4], features[:, :, 4])
