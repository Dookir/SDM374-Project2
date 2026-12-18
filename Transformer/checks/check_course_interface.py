"""Verify the course commands, TTPL return units, and reference-free JSON export."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

import evaluate_transformer as engine
from lehd.TSP import test_tsp as course
import run_validation10
import submit_transformer


class CourseInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.root = Path(self.tmp.name)
        self.files = self.root / 'lehd/TSP/data/test'
        self.files.mkdir(parents=True)
        self.output = self.root / 'out'

    def test_examples_map_to_official_paths_and_flags(self):
        parser = argparse.ArgumentParser()
        course.add_common_args(parser)
        with patch.object(engine, 'ROOT', self.root):
            for size, projection, name in [(1000, 'projection_1k', 'MCTS_tsp1000_test_concorde.txt'),
                                            (0, 'projection_5k', 'TSPlib_scale_ge_1K_n33_ascending.txt')]:
                target = self.files / name
                target.touch()
                args = parser.parse_args(['--problem_size', str(size), '--projection', projection]
                                         + (['--test_in_tsplib', 'True'] if size == 0 else []))
                self.assertEqual(engine.default_dataset(args.problem_size), target)
                self.assertEqual(args.test_in_tsplib, size == 0)
                self.assertEqual(args.views, 8)
            self.assertFalse(parser.parse_args(['--random_insertion', 'False']).random_insertion)

    def test_tsplib_float_distances_mean_of_ratios_and_return_units(self):
        # True perimeters 4 and 6. Rounding 1.5,2,2.5 individually would give 7.
        f = self.files / engine.FILES[0]
        f.write_text("['A', 2, 0,0,1,0,1,1,0,1]\n['B', 6, 0,0,1.5,0,0,2]\n")
        args = argparse.Namespace(problem_size=0, test_in_tsplib=True, projection='projection_5k',
                                  output=self.output, device='cpu')
        with patch.object(engine, 'ROOT', self.root), redirect_stdout(StringIO()) as stream:
            ref, model, value = course.main_test(args)
        self.assertEqual((ref, model, value), (4., 5., .5))
        self.assertIn('Average Gap: 50.0000%', stream.getvalue())
        self.assertIn('avg_aug_gap = 50.000000%', stream.getvalue())
        rows = [json.loads(l) for l in (self.output / 'routes.jsonl').read_text().splitlines()]
        self.assertEqual([(x['name'], x['cities'], x['length']) for x in rows], [('A',4,4.),('B',3,6.)])
        for row in rows:
            self.assertEqual(row['windows'], 0)
            self.assertEqual(row['tour'], row['view_tours'][np.argmin(row['view_lengths'])])

    def test_synthetic_total_ratio_and_no_search(self):
        f = self.root / 'grid.txt'
        f.write_text('0 0 1 0 1 1 0 1 output 1 2 3 4 1\n0 0 3 0 3 3 0 3 output 1 3 2 4 1\n')
        args = argparse.Namespace(problem_size=4, dataset=f, device='cpu', output=self.output)
        with redirect_stdout(StringIO()) as stream:
            ref, model, value = course.main_test(args)
        self.assertAlmostEqual(value, 100 * (model / ref - 1))
        self.assertIn('Teacher SCORE:', stream.getvalue())
        for flag in ('RRC_budget', 'random_insertion'):
            with self.subTest(flag=flag), self.assertRaises(ValueError), redirect_stdout(StringIO()):
                course.main_test(argparse.Namespace(**vars(args), **{flag:1}))

    def test_named_example_and_unknown_reference(self):
        src = self.root / 'other.tsp'
        out = self.root / 'all_result.txt'
        with redirect_stdout(StringIO()):
            src.write_text(submit_transformer.SAMPLE.read_text().replace('NAME: example', 'NAME: renamed'))
            submit_transformer.main([str(src), '--output', str(out), '--device', 'cpu'])
            self.assertRegex(out.read_text(), r'\d+\.\d\d%\s*$')
            src.write_text(src.read_text().replace('1 18 6\n','1 19 6\n'))
            submit_transformer.main([str(src), '--output', str(out), '--device', 'cpu'])
            self.assertNotIn('%', out.read_text())

    def test_npz_predict_without_evaluator_or_csv(self):
        xy = np.array([[0,0],[1,0],[1,1],[0,1]], dtype=np.float32)
        np.savez(self.root / 'inputs_xy.npz', new=xy)
        matrix = np.array([[0,1,2,9],[1,0,1,3],[2,1,0,1],[9,3,1,0]])
        np.savez(self.root / 'distances.npz', new=matrix)
        with redirect_stdout(StringIO()):
            run_validation10.main(['--predict-only','--models','d24','--data',str(self.root),
                                   '--output',str(self.output),'--device','cpu'])
        result = json.loads((self.output/'d24_tours.json').read_text())['new']
        views = json.loads((self.output/'raw/d24.json').read_text())['cases']['new']['view_tours']
        lengths = [sum(matrix[t[i-1], t[i]] for i in range(4)) for t in views]
        self.assertEqual(result, [c+1 for c in views[np.argmin(lengths)]])
        self.assertEqual(sorted(result), [1,2,3,4])
