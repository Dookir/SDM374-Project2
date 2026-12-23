"""Test the portable SDM374 adapter without any course data or GPU."""
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import run_validation10 as run
import score_validation10 as score


class ValidationTests(unittest.TestCase):
    def test_choose_by_matrix_include_closure_and_keep_first_tied_view(self):
        tours = [[0, 1, 2, 3], [0, 1, 3, 2], [0, 2, 3, 1]]
        row = {"view_tours": tours,
               "view_actions": [[[a, b] for a, b in zip(t, t[1:] + t[:1])] for t in tours]}
        matrix = np.array([[0, 1, 2, 9], [1, 0, 1, 3], [2, 1, 0, 1], [9, 3, 1, 0]])

        class Evaluator:
            @staticmethod
            def tour_length(path, d):
                assert sorted(path) == [1, 2, 3, 4]
                return sum(int(d[path[i-1]-1, path[i]-1]) for i in range(4))

        selected, first, info = score.select_views(row, 3, matrix, Evaluator)
        self.assertEqual(info, {"view_index_zero_based": 1, "lengths": [12, 7, 7]})
        self.assertEqual(selected, [1, 2, 4, 3])
        self.assertEqual(first, [1, 2, 3, 4])
        row["view_tours"][0] = tours[1]
        with self.assertRaises(ValueError):
            score.select_views(row, 3, matrix, Evaluator)

    def test_decode_only_needs_no_reference_and_uses_requested_model(self):
        class Solver:
            device = torch.device("cpu")

            def solve_many(self, batch, **kwargs):
                t = list(range(batch.shape[1]))
                actions = [[a, b] for a, b in zip(t, t[1:] + t[:1])]
                return [{"view_tours": [t] * 8, "view_actions": [actions] * 8}]

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            np.savez(path / "inputs_xy.npz", **{str(i): np.eye(3, 2, dtype=np.float32) for i in range(10)})
            with patch.object(run, "load_solver", return_value=Solver()) as load, patch("builtins.print"):
                run.main(["--device", "cpu", "--models", "d24", "--data", tmp, "--output", tmp, "--decode-only"])
            load.assert_called_once_with("cpu", model="base")
            traces = json.loads((path / "raw/d24.json").read_text())
            self.assertEqual(len(traces["cases"]), 10)
            self.assertEqual(len(traces["cases"]["0"]["view_tours"]), 8)
            self.assertFalse((path / "raw/d24_scale.json").exists())
            self.assertFalse((path / "raw/multi.json").exists())
            self.assertFalse((path / "all_length.txt").exists())

    def test_default_predict_only_uses_multi_and_the_two_npz_files(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
            matrix = np.array([[0, 1, 2, 9], [1, 0, 1, 3], [2, 1, 0, 1], [9, 3, 1, 0]])
            np.savez(path / "inputs_xy.npz", example=xy)
            np.savez(path / "distances.npz", example=matrix)
            with redirect_stdout(StringIO()) as stream:
                run.main(["--device", "cpu", "--data", tmp, "--output", tmp, "--predict-only"])
            self.assertEqual(list((path / "raw").glob("*.json")), [path / "raw/multi.json"])
            raw = json.loads((path / "raw/multi.json").read_text())
            row = raw["cases"]["example"]
            self.assertEqual(row["view_ids"], list(range(8)))
            self.assertEqual(row["strategy_codes"], [0, 0, 1, 1, 2, 2, 3, 3])
            views = row["view_tours"]
            lengths = [sum(matrix[t[i-1], t[i]] for i in range(len(t))) for t in views]
            result = json.loads((path / "multi_tours.json").read_text())["example"]
            self.assertEqual(result, [c + 1 for c in views[np.argmin(lengths)]])
            self.assertEqual(sorted(result), [1, 2, 3, 4])
            length = int(min(lengths))
            self.assertIn(f"length={length}", stream.getvalue())
            self.assertIn("Gap=N/A", stream.getvalue())
            self.assertEqual((path / "multi_length.txt").read_bytes(), (path / "all_length.txt").read_bytes())
            with (path / "all_length.txt").open(encoding="utf-8-sig") as report:
                detail, = csv.DictReader(report, delimiter="\t")
            self.assertEqual(detail["instance"], "example")
            self.assertEqual(int(detail["length"]), length)
            self.assertAlmostEqual(float(detail["seconds"]), row["seconds"], places=5)
            self.assertEqual((detail["reference"], detail["gap"]), ("N/A", "N/A"))
            row["strategy_codes"] = [0] * 8
            with self.assertRaisesRegex(ValueError, "fixed Multi"):
                score.check_run(raw, "multi", raw["inputs_sha256"], ["example"])

    def test_reports_keep_primary_model_times_and_references(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as stream:
            path = Path(tmp)
            primary = score.primary_model(("multi", "d24"))
            score.report_cases(path, "multi", [("val01", 105, 2.75, 100)], primary)
            score.report_cases(path, "d24", [("val01", 110, 1.5, 100)], primary)
            self.assertIn("Gap=5.00%", stream.getvalue())
            self.assertIn("Gap=10.00%", stream.getvalue())
            self.assertEqual((path / "multi_length.txt").read_bytes(), (path / "all_length.txt").read_bytes())
            self.assertNotEqual((path / "d24_length.txt").read_bytes(), (path / "all_length.txt").read_bytes())
            with (path / "all_length.txt").open(encoding="utf-8-sig") as f:
                detail, = csv.DictReader(f, delimiter="\t")
            self.assertEqual((detail["reference"], detail["gap"]), ("100", "5.00%"))
            self.assertEqual(float(detail["seconds"]), 2.75)

    def test_bundled_traces_match_checksums_and_replay_every_edge(self):
        reference = json.loads((score.ROOT / "validation10/summary.json").read_text(encoding="utf-8"))
        for model, expected in score.WEIGHTS.items():
            f = score.ROOT / "validation10/raw" / (model + ".json")
            raw = json.loads(f.read_text(encoding="utf-8"))
            score.check_run(raw, model, reference["data_sha256"]["inputs_xy.npz"], raw["cases"])
            self.assertEqual(raw["inputs_sha256"], reference["data_sha256"]["inputs_xy.npz"])
            self.assertEqual(raw["weights"], expected)
            self.assertEqual(raw["rrc"], 0)
            self.assertEqual(len(raw["cases"]), 10)
            for row in raw["cases"].values():
                self.assertEqual(len(row["view_tours"]), 1 if model == "lehd_fused" else 8)
                self.assertEqual(len(row["view_actions"]), len(row["view_tours"]))
                for t, actions in zip(row["view_tours"], row["view_actions"]):
                    self.assertEqual(t, score.replay(actions, len(t)))


if __name__ == "__main__":
    unittest.main()
