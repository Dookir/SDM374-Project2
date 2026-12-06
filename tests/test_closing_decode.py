"""Check that generation traces certify chronology as well as the resulting cycle."""
import unittest

import numpy as np

from tsp_neural.closing_decode import distinct_cycles, replay


class ReplayTests(unittest.TestCase):
    def test_precommitted_return_appears_at_the_end_of_the_serialized_route(self):
        self.assertEqual(replay([(4, 0), (0, 2), (2, 1), (1, 3), (3, 4)], 5), [0, 2, 1, 3, 4])

    def test_fragment_merge_order_can_differ_from_visit_order(self):
        self.assertEqual(replay([(2, 3), (0, 1), (1, 2), (3, 0)], 4), [0, 1, 2, 3])

    def test_invalid_actions_are_rejected_at_the_first_illegal_step(self):
        with self.assertRaisesRegex(ValueError, "component"):
            replay([(0, 1), (1, 2), (2, 0), (2, 3)], 4)
        with self.assertRaisesRegex(ValueError, "degree"):
            replay([(0, 1), (0, 2), (0, 3), (2, 3)], 4)
        with self.assertRaisesRegex(ValueError, "integer"):
            replay(np.asarray([(0, 1), (1, 2), (2, 0)], dtype=float), 3)

    def test_view_counts_treat_reversed_cycles_as_equal(self):
        self.assertEqual(distinct_cycles([[0, 1, 2, 3], [0, 3, 2, 1], [0, 2, 1, 3]]), 2)
