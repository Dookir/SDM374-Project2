"""Exercise the TTPL adapter with deterministic traces and known closed lengths."""
import contextlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import evaluate_transformer as adapter
from tsp_neural.closing_decode import ClosingSolver, tours_to_actions
from tsp_neural.data import instance_id
from tsp_neural.direct_metrics import Cohort


class TinyConstructor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(()))
        self.cases = 0

    def construct(self, frames):
        self.cases += len(frames)
        # 0-2-1-3 crosses the square. Rotation by 180 degrees selects its perimeter.
        tours = [[0, 2, 1, 3] if f[0, 0] == 0 else [0, 1, 2, 3] for f in frames]
        return tours_to_actions(tours)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root / "ttpl.txt"
        self.baseline = self.root / "lehd.jsonl"
        self.output = self.root / "bench"
        self.dataset.write_text("0 0 1 0 1 1 0 1 output 1 2 3 4 1\n"
                                "0 0 3 0 3 3 0 3 output 1 3 2 4\n")
        self.cohort = Cohort.read(self.dataset)
        self.entries = [dict(id=instance_id(points), tour=tour) for points, tour in zip(
            self.cohort.points, ([0, 1, 2, 3], [0, 2, 1, 3]))]
        self.baseline.write_text("".join(json.dumps(row) + "\n" for row in reversed(self.entries)))

    def test_all_view_counts_are_true_decode_budgets(self):
        for views, ids in adapter.VIEWS.items():
            model = TinyConstructor()
            solver = ClosingSolver(model)
            result = adapter.decode(solver, self.cohort.points, views)
            self.assertEqual(model.cases, views * 2)
            for row, coords in zip(result, self.cohort.points):
                solver.validate_output(coords, row, views, "euclidean")
                self.assertEqual(row["tour"], [0, 2, 1, 3] if views == 1 else [0, 1, 2, 3])
                self.assertEqual(len(row["view_tours"]), len(ids))

    def test_metrics_remeasure_and_match_by_digest(self):
        with patch.object(adapter, "load_solver", return_value=ClosingSolver(TinyConstructor())), \
                patch.object(torch, "set_num_threads"), contextlib.redirect_stdout(StringIO()):
            result = adapter.main(["--dataset", str(self.dataset), "--baseline-jsonl", str(self.baseline),
                                   "--batch-size", "1", "--output", str(self.output), "--device", "cpu",
                                   "--model", "base", "--views", "4", "--projection", "projection_1k", "--problem_size", "4"])
        self.assertAlmostEqual(result["avg_aug_gap"], 100 * (16 / (4 + 6 + 6 * np.sqrt(2)) - 1))
        self.assertAlmostEqual(result["baseline_avg_aug_gap"], 0.)
        self.assertEqual([result[k] for k in ("wins", "ties", "losses")], [1, 1, 0])
        self.assertFalse(result["projection_applied"])
        self.assertEqual(result["valid_tours"], 2)
        self.assertEqual(len(result["batches"]), 2)
        self.assertGreater(result["batch_seconds"], 0.)
        rows = list(map(json.loads, (self.output / "routes.jsonl").read_text().splitlines()))
        self.assertEqual([r["id"] for r in rows], self.cohort.keys)
        self.assertEqual(rows[0]["view_indices"], [0, 5, 3, 6])
        self.assertEqual(rows[0]["windows"], 0)
        self.assertEqual(json.loads((self.output / "summary.json").read_text())["wins"], 1)

    def test_reject_unpaired_or_corrupt_baselines(self):
        for change in [dict(id="unknown"), dict(id=self.entries[1]["id"]), dict(length=9),
                       dict(reference=1), dict(tour=[1, 2, 3, 4]), dict(tour=[0, 2, 3, 3]), dict(windows=1)]:
            rows = [dict(self.entries[0], **change), self.entries[1]]
            self.baseline.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaises(ValueError):
                adapter.baseline_lengths(self.baseline, self.cohort)
