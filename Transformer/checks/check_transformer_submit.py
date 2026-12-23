"""The Transformer entry point can construct routes before reference lengths are known."""
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import submit_transformer as cli


class TriangleSolver:
    def solve_many(self, points, *, mode, metric, include_views):
        # Restrict the fake solver to coordinates and decoding options.
        assert points.shape == (1, 3, 2) and mode == "square" and metric == "EUC_2D" and include_views
        length = 12.0 if points[0, 1, 0] == 3 else 3.0
        tour = [0, 1, 2]
        actions = [[0, 1], [1, 2], [2, 0]]
        return [dict(tour=tour, view=0, view_tours=[tour] * 8, view_actions=[actions] * 8,
                     length=length, view_lengths=[length] * 8)]


class TransformerSubmissionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.first = self.root / "b.tsp"
        self.second = self.root / "a.tsp"
        for file, x, y in ((self.first, 3, 4), (self.second, 1, 1)):
            file.write_text("TYPE: TSP\nDIMENSION: 3\nEDGE_WEIGHT_TYPE: EUC_2D\n"
                            f"NODE_COORD_SECTION\n1 0 0\n2 {x} 0\n3 0 {y}\nEOF\n")
        self.result = self.root / "all_result.txt"
        self.traces = self.result.with_suffix(".routes.json")
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())

    def invoke(self, *args, output=None):
        log = io.StringIO()
        with redirect_stdout(log), redirect_stderr(log):
            cli.main([*map(str, args), "--device", "cpu", "--output", str(output or self.result)])
        return log.getvalue()

    def test_unscored_output_replaces_old_gap_and_can_be_scored_without_weights(self):
        self.result.write_text("stale 0.00%\n")
        with patch.object(cli, "load_solver", return_value=TriangleSolver()):
            log = self.invoke(self.first, self.second)
            self.assertIn("unscored", log)
            self.assertIn("b.tsp | length=12 | time=", log)
            self.assertEqual(log.count("reference=N/A | Gap=N/A"), 2)
        self.assertEqual(self.result.read_text(), "1 2 3\n1 2 3\n")
        rows = json.loads(self.traces.read_text())
        self.assertEqual([row["file"] for row in rows], ["b.tsp", "a.tsp"])
        self.assertEqual([row["length"] for row in rows], [12.0, 3.0])
        times = [format(row["seconds"], ".6f") for row in rows]
        report = self.root / "all_length.txt"
        header = "instance\tlength\tseconds\treference\tgap"
        self.assertEqual(report.read_text().splitlines(), [
            header, f"b.tsp\t12\t{times[0]}\tN/A\tN/A", f"a.tsp\t3\t{times[1]}\tN/A\tN/A"])
        with patch.object(cli, "load_solver", side_effect=AssertionError):
            log = self.invoke("--score-only", self.traces, "--references", 10, 3)
            self.assertIn("reference=10 | Gap=20.00%", log)
        self.assertEqual(report.read_text().splitlines(), [
            header, f"b.tsp\t12\t{times[0]}\t10\t20.00%", f"a.tsp\t3\t{times[1]}\t3\t0.00%"])
        self.assertEqual(self.result.read_text(), "1 2 3 20.00%\n1 2 3 0.00%\n")
        self.assertEqual(json.loads(self.traces.read_text()), rows)

    def test_explicit_references_score_in_input_order_and_create_parent_directory(self):
        out = self.root / "new" / "result.txt"
        with patch.object(cli, "load_solver", return_value=TriangleSolver()):
            self.invoke(self.second, self.first, "--references", 9, 12, output=out)
        self.assertEqual(out.read_text(), "1 2 3 -66.67%\n1 2 3 0.00%\n")
        self.assertIn("\t9\t-66.67%", (out.parent / "result_length.txt").read_text())
        self.assertEqual(cli.verify(out.with_suffix(".routes.json")), 2)

    def test_bad_references_and_conflicting_destinations_never_run_inference(self):
        with patch.object(cli, "load_solver", side_effect=AssertionError):
            for refs in ((0,), (-1,), ("nan",), ("inf",), (12, 3)):
                with self.subTest(refs=refs), self.assertRaises(SystemExit):
                    self.invoke(self.first, "--references", *refs)
            for args in (("--score-only", self.traces),
                         (self.first, "--score-only", self.traces, "--references", 12),
                         (self.traces,), (self.result,), (self.root / "all_length.txt",)):
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    self.invoke(*args)
        self.assertFalse(self.result.exists())
        self.assertFalse(self.traces.exists())

    def test_scoring_rejects_stale_inputs_changed_actions_and_overwrite_attempts(self):
        with patch.object(cli, "load_solver", return_value=TriangleSolver()):
            self.invoke(self.first)
        certificate = self.traces.read_text()
        args = ("--score-only", self.traces, "--references", 12)
        for output in (self.traces, self.first):
            with self.subTest(output=output), self.assertRaises(SystemExit):
                self.invoke(*args, output=output)
        with self.assertRaises(SystemExit):
            self.invoke(*args, 14)
        rows = json.loads(certificate)
        rows[0]["view_actions"][0][0] = [0, 0]
        self.traces.write_text(json.dumps(rows))
        with self.assertRaises(SystemExit):
            self.invoke(*args)
        self.traces.write_text(certificate)
        self.first.write_text("NAME: changed\n" + self.first.read_text())
        with self.assertRaises(SystemExit):
            self.invoke(*args)
        self.assertEqual(self.result.read_text(), "1 2 3\n")


if __name__ == "__main__":
    unittest.main()
