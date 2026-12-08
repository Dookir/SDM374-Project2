"""Regression checks for released assets and relocatable route certificates."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from tsp_neural.closing_submit import generate_routes, verify
from tsp_neural.evaluate import score_submission
from tsp_neural.released import ANCHOR, BIDIRECTIONAL, load_solver


class TriangleSolver:
    def solve_many(self, points, **kwargs):
        tour = [0, 1, 2]
        actions = [[0, 1], [1, 2], [2, 0]]
        return [dict(tour=tour, view=0, view_tours=[tour] * 8,
                     view_actions=[actions] * 8, length=12.0, view_lengths=[12.0] * 8)]


class ReleasedTests(unittest.TestCase):
    def test_mismatched_asset_is_rejected_before_loading(self):
        with TemporaryDirectory() as directory:
            assets = Path(directory)
            (assets / BIDIRECTIONAL).write_bytes(b"invalid checkpoint")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                load_solver(assets)

    def test_learned_anchor_uses_the_shared_anchor_checkpoint(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, ANCHOR):
                load_solver(directory, model="a1-anchor-learned")

    def test_original_lehd_requires_only_the_pinned_backbone(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "TSPModel.py"):
                load_solver(directory, model="lehd-original")

    def test_verification_and_scoring_accept_relocated_and_legacy_certificates(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            bundle = base / "bundle"
            bundle.mkdir()
            instance = bundle / "triangle.tsp"
            instance.write_text("TYPE: TSP\nDIMENSION: 3\nEDGE_WEIGHT_TYPE: EUC_2D\n"
                                "NODE_COORD_SECTION\n1 0 0\n2 3 0\n3 0 4\nEOF\n")
            generate_routes(TriangleSolver(), "a2-learned", [instance], bundle / "routes.json")
            moved = base / "moved"
            shutil.move(bundle, moved)
            certificate = moved / "routes.json"
            scored = moved / "submission.txt"
            self.assertEqual(verify(certificate), 1)
            score_submission(certificate, [12], scored)
            self.assertEqual(scored.read_text(), "1 2 3 0.00%\n")

            rows = json.loads(certificate.read_text())
            rows[0]["file"] = str((moved / instance.name).resolve())
            certificate.write_text(json.dumps(rows))
            self.assertEqual(verify(certificate), 1)
            score_submission(certificate, [12], scored)
            self.assertEqual(scored.read_text(), "1 2 3 0.00%\n")
