import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from tsp_neural.direct_decode import DirectSolver, transformed
from tsp_neural.direct_submit import generate, verify
from tsp_neural.evaluate import score_submission


class CoordinatePolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1., .46]))

    def prepare(self, points):
        return points @ self.weight

    def logits(self, cache, available, start, current, previous, *, fused=False):
        return cache.gather(1, available)


class DirectDecodeTest(unittest.TestCase):
    def setUp(self):
        self.solver = DirectSolver(CoordinatePolicy(), view_batch=8)
        self.points = np.random.default_rng(0).random((2, 7, 2)) * 3

    def test_every_view_retains_the_exact_sequence_of_network_choices(self):
        for mode in ("single", "square", "rotation"):
            rows = self.solver.solve_many(self.points, mode=mode, include_views=True)
            for points, row in zip(self.points, rows):
                self.assertEqual(len(row["view_tours"]), 1 if mode == "single" else 8)
                for index, tour in enumerate(row["view_tours"]):
                    coords = transformed(points, mode, index)
                    scores = coords @ [1., .46]
                    expected = np.r_[0, 1 + np.argsort(-scores[1:], kind="stable")]
                    np.testing.assert_array_equal(tour, expected)
                self.assertEqual(row["tour"], row["view_tours"][np.argmin(row["view_lengths"])])

    def test_selects_on_original_integer_edges_with_first_view_winning_ties(self):
        a = self.solver.solve_many(self.points[:1], mode="square", metric="euclidean")[0]
        b = self.solver.solve_many(self.points[:1], mode="square", metric="EUC_2D")[0]
        self.assertEqual(b["view_lengths"], [10, 11, 11, 10, 10, 10, 10, 10])
        self.assertEqual(b["view"], 0)
        self.assertNotEqual(a["tour"], b["tour"])

    def test_certificate_replay_and_independent_teacher_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tsp, routes, scored = root / "input.tsp", root / "routes.json", root / "result.txt"
            points = self.points[0]
            lines = [f"{i} {x} {y}" for i, (x, y) in enumerate(points, 1)]
            tsp.write_text("TYPE: TSP\nEDGE_WEIGHT_TYPE: EUC_2D\nDIMENSION: 7\nNODE_COORD_SECTION\n"
                           + "\n".join(lines) + "\nEOF\n")
            selection = (self.solver, "test", "square")
            generate(*selection, [tsp], routes)
            self.assertEqual(verify(routes, selection), 1)
            rows = json.loads(routes.read_text())
            score_submission(routes, [10], scored)
            self.assertEqual(scored.read_text(), " ".join(map(str, rows[0]["tour"])) + " 0.00%\n")
            # A different equal-length tour still fails the exact trace check.
            rows[0]["tour"] = rows[0]["view_tours"][5]
            routes.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "unmodified neural output"):
                verify(routes)


if __name__ == "__main__":
    unittest.main()
