"""The default command must produce one course submission. Comparisons are opt-in."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import run
import submit_transformer as cli


class CourseEntryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.root = Path(tmp.name)
        self.result = self.root / "instances/all_result.txt"
        self.certificate = self.result.with_suffix(".routes.json")
        wrapped = patch.object(cli, "RESULT", self.result)
        wrapped.start()
        self.addCleanup(wrapped.stop)

    def invoke(self, *argv):
        log = io.StringIO()
        with redirect_stdout(log), redirect_stderr(log):
            run.main([str(x) for x in argv])
        return log.getvalue()

    def test_default_and_each_bundled_head_submit_exactly_one_tour(self):
        self.assertEqual(cli.SAMPLE, run.ROOT / "instances/example.tsp")
        with patch.object(torch.cuda, "is_available", return_value=False):
            for variant in (None, "multi", "base", "scale", "hidden"):
                with self.subTest(model=variant):
                    log = self.invoke(*(() if variant is None else ("--model", variant)))
                    row, = json.loads(self.certificate.read_text())
                    if variant is None:
                        self.assertGreater(row["seconds"], 0)
                        self.assertIn("example.tsp | length=444 | time=", log)
                        self.assertIn("reference=444 | Gap=0.00%", log)
                        report = self.result.parent / "all_length.txt"
                        self.assertIn(f"\t444\t{row['seconds']:.6f}\t444\t0.00%", report.read_text())
                    self.assertEqual(row["variant"].split("/")[:2],
                                     [cli.MODEL] if variant == "base" else [cli.MODEL, variant or "multi"])
                    line, = self.result.read_text().splitlines()
                    self.assertEqual(line.split()[:-1], list(map(str, row["tour"])))
                    self.assertEqual(sorted(row["tour"]), list(range(1, 21)))
                    self.assertRegex(line.split()[-1], r"^\d+\.\d{2}%$")
                    self.assertEqual(cli.verify(self.certificate), 1)

    def test_sample_reference_is_used_only_for_matching_coordinates(self):
        other = self.root / "example.tsp"
        other.write_text("TYPE: TSP\nDIMENSION: 3\nEDGE_WEIGHT_TYPE: EUC_2D\n"
                         "NODE_COORD_SECTION\n1 0 0\n2 3 0\n3 0 4\nEOF\n")
        self.invoke(cli.SAMPLE, other, "--device", "cpu")
        known, blind = self.result.read_text().splitlines()
        self.assertTrue(known.endswith(" 0.00%"))
        self.assertEqual(sorted(blind.split()), ["1", "2", "3"])
        report = self.result.parent / "all_length.txt"
        before = report.read_bytes()
        with patch.object(cli, "load_solver", side_effect=AssertionError):
            log = self.invoke("--score-only", self.certificate)
        self.assertIn("length=12 | time=", log)
        self.assertEqual(log.count("Gap=N/A"), 1)
        self.assertEqual(report.read_bytes(), before)

    def test_explicit_demo_keeps_separate_outputs(self):
        # The demo locates its scale adapter relative to the run.py directory.
        with patch.object(run, "ROOT", self.root):
            (self.root / "weights").mkdir()
            adapter = cli.MODEL_ASSETS / "scale-0900.pt"
            (self.root / "weights" / adapter.name).write_bytes(adapter.read_bytes())
            self.invoke("--model", "both", "--device", "cpu")
        for name in ("base", "scale"):
            self.assertTrue((self.root / "runs" / name / "all_result.txt").is_file())
        self.assertFalse(self.result.exists())

    def test_custom_adapter_order_output_and_scoring(self):
        first, second = self.root / "z.tsp", self.root / "a.tsp"
        for path, x, y in ((first, 3, 4), (second, 1, 1)):
            path.write_text("TYPE: TSP\nDIMENSION: 3\nEDGE_WEIGHT_TYPE: EUC_2D\n"
                            f"NODE_COORD_SECTION\n1 0 0\n2 {x} 0\n3 0 {y}\nEOF\n")
        output = self.root / "custom.txt"
        self.invoke(first, second, "--references", 10, 3, "--output", output, "--device", "cpu",
                    "--adapter", cli.MODEL_ASSETS / "scale-0900.pt")
        cert = output.with_suffix(".routes.json")
        rows = json.loads(cert.read_text())
        self.assertEqual([r["file"] for r in rows], ["z.tsp", "a.tsp"])
        self.assertTrue(all("/scale/" in r["variant"] for r in rows))
        self.assertEqual([s.split()[-1] for s in output.read_text().splitlines()], ["20.00%", "0.00%"])
        self.assertFalse(self.result.exists())
        with patch.object(cli, "load_solver", side_effect=AssertionError):
            self.invoke("--score-only", cert, "--references", 12, 3)
        self.assertEqual([s.split()[-1] for s in self.result.read_text().splitlines()], ["0.00%", "0.00%"])

    def test_conflicting_and_invalid_options_fail_before_inference(self):
        with patch.object(cli, "load_solver", side_effect=AssertionError):
            for args in (("--model", "both", "--output", self.result),
                         ("--model", "both", cli.SAMPLE),
                         ("--model", "scale", "--adapter", "x.pt"),
                         ("--model", "base", "--model", "scale"),
                         ("--output", "a.txt", "--output", "b.txt"),
                         ("--output", cli.SAMPLE),
                         (cli.SAMPLE, cli.SAMPLE, "--references", 444),
                         ("--references", -1)):
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    self.invoke(*args)
        self.assertFalse(self.result.exists())
        self.assertFalse(self.certificate.exists())


if __name__ == "__main__":
    unittest.main()
