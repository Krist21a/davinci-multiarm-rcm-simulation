from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/k) for k in ('vision', 'learn')]
import m6_hinge_parallax_v5_2 as optical


class HingeParallaxV5_2(unittest.TestCase):
    def test_final_step_maximizes_worst_clearance_within_limits_and_travel(self):
        J = np.diag([10., 10.])
        tasks = [
            (np.array([1., 0.]), J, 2.),
            (np.array([1., 1.]), J, 3.),
        ]
        q = np.array([5.6, 1.])
        limit = np.array([6., 6.])
        radius = 1.25
        seed = np.array([.3, .4])
        delta = optical._max_clearance(tasks, q, limit, radius, seed)
        self.assertTrue(np.all(delta >= np.maximum(-limit-q, -radius)))
        self.assertTrue(np.all(delta <= np.minimum(limit-q, radius)))
        self.assertLessEqual(np.linalg.norm(delta), radius+1e-9)
        self.assertGreater(optical._clearance(tasks, delta), optical._clearance(tasks, seed)+1.)

    def test_nonfinal_remaining_values_dispatch_to_v5_1_baseline(self):
        answer = object()
        for remaining in (0, 2, 3):
            with self.subTest(remaining=remaining), patch.object(optical, 'baseline', return_value=answer) as base:
                result = optical.proposal(None, None, None, None, None, None, None, remaining)
                self.assertIs(result, answer)
                base.assert_called_once_with(None, None, None, None, None, None, None, remaining)

    def test_final_step_returns_none_when_baseline_has_no_motion(self):
        with patch.object(optical, 'baseline', return_value=None) as base:
            result = optical.proposal(None, None, None, None, None, None, None, 1)
            self.assertIsNone(result)
            base.assert_called_once_with(None, None, None, None, None, None, None, 1)


if __name__ == '__main__':
    unittest.main()
