"""Synthetic decomposition tests for the Phase 3.2 late-error audit."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'/'analysis'))

from phase32_late_error_audit import measure


def synthetic_inputs():
    y = np.array([0., 1., 0.])
    nodes = np.zeros((14, 24, 3))
    nodes[10, 16] = np.array([.0008, .00003, -.0004])
    nodes[10, 7] = np.array([.01, -.02, .03])
    tcp = np.zeros(3)
    q = np.zeros(6)
    tip = np.array([.0002, -.00002, -.0001])
    raw = np.array([-.0003, .00006, .0002])
    corrected = np.array([.0004, .00005, -.0003])
    limit = np.array([.0007, .00005, .0001])
    m = dict(sha256='synthetic-frame-sha', tick=31, closed=True, work_prefix=9, closures=5)
    sidecar = dict(sha256='synthetic-sidecar-sha')
    optics = dict(axis=y.copy(), q=q.copy(), side=1, raw_side=1, recovered=False,
                  marker_rms_mm=.025, marker_pixels={'distal': 12, 'proximal': 13, 'third': 9},
                  limit=limit, tip=tip, raw=raw, corrected=corrected, disp=limit-tip)
    truth = dict(frame_sha256=np.array(m['sha256']), tick=np.array(m['tick']), closed=np.array(True),
                 q=q.copy(), nodes_world=nodes, tcp_world=tcp)
    return '024_work', m, sidecar, optics, truth, .070, .070


class LateErrorMeasureTests(unittest.TestCase):
    def test_rotated_axial_decomposition_signs_units_and_column(self):
        result = measure(*synthetic_inputs())
        self.assertEqual(result['frame'], '024_work')
        self.assertEqual(result['raw_outer_column'], 16)
        self.assertEqual(result['selected_outer_column'], 16)
        self.assertIs(result['selected_station_used_fallback'], False)
        self.assertAlmostEqual(result['outer_to_center_mm'], .030, delta=1e-12)
        self.assertAlmostEqual(result['raw_station_mm'], .030, delta=1e-12)
        self.assertAlmostEqual(result['inverse_mm'], -.010, delta=1e-12)
        self.assertAlmostEqual(result['construction_mm'], 0., delta=1e-12)
        self.assertAlmostEqual(result['bank_mm'], .050, delta=1e-12)
        self.assertAlmostEqual(result['tip_mm'], .020, delta=1e-12)
        self.assertAlmostEqual(result['estimated_remaining_mm'], .070, delta=1e-12)
        self.assertAlmostEqual(result['actual_remaining_mm'], 0., delta=1e-12)
        self.assertAlmostEqual(result['total_mm'], .070, delta=1e-12)
        self.assertAlmostEqual(
            result['bank_mm'],
            result['outer_to_center_mm']+result['raw_station_mm']+result['inverse_mm']+result['construction_mm'],
            delta=1e-12)
        self.assertAlmostEqual(result['total_mm'], result['bank_mm']+result['tip_mm'], delta=1e-12)

    def test_mismatched_frame_binding_rejected(self):
        for field in ('frame_sha256', 'tick', 'q'):
            args = list(synthetic_inputs())
            truth = args[4]
            if field == 'frame_sha256':
                truth[field] = np.array('different-frame-sha')
            elif field == 'tick':
                truth[field] = np.array(32)
            else:
                truth[field] = np.ones(6)
            with self.subTest(field=field), self.assertRaises(ValueError):
                measure(*args)

    def test_disagreement_with_archived_scores_rejected(self):
        for index, label in ((5, 'original'), (6, 'audited')):
            args = list(synthetic_inputs())
            args[index] = .071
            with self.subTest(score=label), self.assertRaises(ValueError):
                measure(*args)


if __name__ == '__main__':
    unittest.main()
