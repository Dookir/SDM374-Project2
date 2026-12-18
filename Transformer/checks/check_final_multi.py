"""Release checks for the actual frozen Multi model and public interfaces."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from lehd.TSP import test_tsp
import submit_transformer as cli
from tsp_neural.checkpoints import sha256
from tsp_neural.closing_decode import certify_output
from tsp_neural.direct_decode import SQUARE, transformed


class FinalMultiTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_dense_case_uses_frozen_head_and_exact_strategy_order(self):
        # The small course example can switch off the geometric residual.
        # This case forces it on and also catches a silent fallback to base.
        x = np.random.default_rng(0).uniform(size=(35, 2))
        x[1:-1] *= .03
        x[-1] = 1.
        solver = cli.load_solver("cpu")
        config = json.loads((cli.ROOT / "selection.json").read_text())
        self.assertEqual(config["candidate"], solver.model.head.arm)
        self.assertEqual(config["candidate"], "multi")
        self.assertEqual(config["views"], list(range(8)))
        self.assertEqual(config["strategy_codes"], [0, 0, 1, 1, 2, 2, 3, 3])
        self.assertEqual(sha256(cli.MODEL_ASSETS / "multi.pt"),
                         "b32698a85133a8d14d7418a10aa97aa27b0bf8cb0590fcfbf77e2cb11074ecc5")
        seen = []
        hook = solver.model.head.register_forward_pre_hook(
            lambda m, inputs: seen.append(inputs[2].flatten().tolist()))
        try:
            row, = solver.solve_many(x[None], include_views=True)
        finally:
            hook.remove()
        self.assertEqual(seen, [config["strategy_codes"]] * (len(x) - 2))
        self.assertEqual(row["strategy_codes"], config["strategy_codes"])
        self.assertEqual(row["view_ids"], config["views"])
        certify_output(x, row, 8, "euclidean")
        self.assertEqual(row["tour"], solver.solve(x, mode=SQUARE, metric="euclidean"))
        base, = cli.load_solver("cpu", model="base").solve_many(x[None], mode=SQUARE, include_views=True)
        self.assertNotEqual(row["view_tours"], base["view_tours"])
        frames = np.stack([transformed(x, SQUARE, i) for i in range(8)])
        np.testing.assert_array_equal(row["view_actions"],
                                      solver.model.construct_with_codes(frames, config["strategy_codes"]))

    def test_unmodified_course_invocation_selects_multi(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            for size, file in ((12, "ttpl_demo.txt"), (0, "tsplib_format_demo.txt")):
                out = Path(tmp) / str(size)
                args = argparse.Namespace(problem_size=size, test_in_tsplib=(size == 0),
                                          projection="projection_5k" if size == 0 else "projection_1k",
                                          dataset=cli.ROOT / "instances" / file, device="cpu", output=out)
                ref, length, gap = test_tsp.main_test(args)
                self.assertEqual(ref, length)
                self.assertEqual(gap, 0.)
                summary = json.loads((out / "summary.json").read_text())
                self.assertEqual(summary["model"], "deep-d24-w128-multi")
                self.assertEqual(summary["adapter_sha256"], sha256(cli.MODEL_ASSETS / "multi.pt"))
                self.assertEqual(summary["views"], 8)
                self.assertEqual(summary["reconstruction_budget"], 0)
                for row in map(json.loads, (out / "routes.jsonl").read_text().splitlines()):
                    self.assertEqual(row["strategy_codes"], [0, 0, 1, 1, 2, 2, 3, 3])
                    self.assertEqual(row["tour"], row["view_tours"][np.argmin(row["view_lengths"])])

    def test_multi_missing_weights_and_wrong_view_budget_fail_closed(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                cli.load_solver("cpu", lab_weights=tmp)
        with self.assertRaisesRegex(ValueError, "requires --views 8"), redirect_stdout(StringIO()):
            test_tsp.main_test(argparse.Namespace(views=4, device="cpu"))
