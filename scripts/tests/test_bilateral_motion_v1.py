"""Regression checks for the transfer pilot and the bounded unloading controller."""
import csv
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'analysis')]
import run_bilateral_motion_v1 as motion
import run_bilateral_transfer_v1 as transfer
import verify_bilateral_transfer_v1 as pilot
import verify_bilateral_motion_v1 as audit
import run_bilateral_motion_v2 as refresh
import verify_bilateral_motion_v2 as replay


class Transfer(unittest.TestCase):
    def test_lateral_bracketing_is_signed_and_needs_two_points(self):
        for sample in ([], [-1.], [-1., 0.], [1., -.1], [.1, .2, -.1]):
            self.assertFalse(transfer.one_sided(sample))
        for sample in ([-1., -.01], [.01, 1.]):
            self.assertTrue(transfer.one_sided(sample))
        with self.assertRaises(ValueError):
            transfer.one_sided([np.nan, -.04])

    def test_first_step_warning_keeps_original_second_step_checks(self):
        def decision(left=.05, right=.0477, first=.0427, attempt=0):
            return transfer.probe_action(attempt, dict(psm1=.05, psm3=first),
                                         dict(psm1=left, psm3=right), .05, .9)
        self.assertEqual(decision(), 'psm3')
        self.assertIsNone(decision(attempt=1))
        self.assertIsNone(decision(first=.9*.05))
        self.assertIsNone(decision(right=.05))
        self.assertEqual(decision(left=.039), 'psm1')
        self.assertEqual(decision(right=.039, attempt=1), 'psm3')
        for kw in (dict(left=.039, right=.039), dict(first=np.nan), dict(right=np.inf), dict(attempt=2)):
            with self.assertRaises(ValueError):
                decision(**kw)

    def test_pilot_receipt_preserves_all_eight_conditions(self):
        report = pilot.read(transfer.RESULT)
        batch = transfer.manifest()
        self.assertEqual(report['verifier_sha256'], pilot.sha(Path(pilot.__file__)))
        self.assertEqual(report['batch_sha256'], transfer.parent.digest(batch))
        rows = report['cases']
        counts = pilot.summarize(rows, batch)
        self.assertEqual(counts, dict(scheduled=8, qualified=8, controls_matched=4, target_met=True))
        for key, value in counts.items():
            self.assertEqual(report[key], value)
        cases = {r['name']: r for r in rows}
        h, f = cases['fresh_h_plus'], cases['near_f_plus']
        self.assertTrue(h['decision']['warning'])
        self.assertEqual([s['kind'] for s in h['setup']['actions']], ['reseat', 'probe'])
        self.assertEqual(h['setup']['extra_steps'], 28)
        self.assertLess(h['previous_transport_mm'], .16)
        self.assertGreaterEqual(h['initial']['psm3']['transport_mm'], .16)
        self.assertTrue(f['decision']['recenter'])
        self.assertLess(f['previous_margin_mm'], .05)
        self.assertGreaterEqual(f['hold']['psm1']['second_margin_mm'], .05)
        with self.assertRaises(ValueError):
            pilot.summarize(rows[:-1], batch)
        h['transport_mm']['psm3'][-1] = .15
        with self.assertRaises(ValueError):
            pilot.summarize(rows, batch)

    def test_worker_restores_frozen_trial(self):
        cls, fn = motion.parent.Trial, motion.prior.previous.endpoint
        for mod, target in ((transfer, transfer.pilot), (motion, motion.parent)):
            with patch.object(target, 'worker', side_effect=ValueError('abort')):
                with self.assertRaisesRegex(ValueError, 'abort'):
                    mod.worker(24780, [])
            self.assertIs(motion.parent.Trial, cls)
            self.assertIs(motion.prior.previous.endpoint, fn)


class Taper(unittest.TestCase):
    def test_when_taper_is_allowed(self):
        cfg = dict(max_step_mm=.025, target=.11, deadband=.002)
        for tick, expected in ((16, .025), (19, .025), (22, .0125), (25, .005), (28, .005)):
            self.assertEqual(motion.limit(True, 3, tick, .1, .12, cfg), expected)
            self.assertEqual(motion.limit(True, 3, tick, .1, .12, dict(cfg, max_step_mm=.005)), .005)
        for inputs in ((False, 3, 25, .1, .12), (True, 2, 25, .1, .12), (True, 4, 25, .1, .12),
                       (True, 3, 25, np.nextafter(.1, 1), .12), (True, 3, 25, .09, .111),
                       (True, 3, 25, .09, .105)):
            self.assertEqual(motion.limit(*inputs, cfg), .025)
        for pull, strain in ((np.nan, .12), (.1, np.inf), (-.01, .11), (.21, .12)):
            with self.assertRaises(ValueError):
                motion.limit(True, 3, 22, pull, strain, cfg)

    def test_motion_grid_keeps_controls_and_signed_pairs(self):
        batch = motion.manifest()
        self.assertEqual(len(batch['cases']), 16)
        self.assertEqual(set(batch['motion']['controls']), set(batch['transfer']['controls']))
        for key in batch['motion']['groups']:
            pos, neg = [batch['cases'][key+'_'+s] for s in ('plus', 'minus')]
            self.assertEqual(pos, dict(neg, offset_v_mm=-neg['offset_v_mm']))
            self.assertGreater(pos['offset_v_mm'], 0.)


class MotionEvidence(unittest.TestCase):
    def test_v1_refusal_cannot_vanish_from_the_denominator(self):
        batch = motion.manifest()
        report = audit.read(motion.RESULT)
        self.assertEqual(report['batch_sha256'], motion.parent.digest(batch))
        self.assertEqual(report['verifier_sha256'], audit.sha(Path(audit.__file__)))
        counts = audit.summarize(report['cases'], batch)
        self.assertEqual(counts['rejected'], ['fresh_i_minus'])
        self.assertEqual(counts['challenge']['qualified'], 11)
        self.assertFalse(counts['target_met'])
        for k, v in counts.items():
            self.assertEqual(report[k], v)
        case = next(r for r in report['cases'] if r['name'] == 'fresh_i_minus')
        self.assertLess(case['fourth']['peak_mm'], .05)
        self.assertGreaterEqual(case['fourth']['residual_mm'], .05)
        self.assertEqual(case['closures'], 3)
        for changes in (dict(released=True), dict(closures=4), dict(reserve_pass=True)):
            with self.assertRaises(ValueError):
                audit.valid_row(dict(case, **changes))

    def test_opening_update_uses_only_the_measured_trend(self):
        points = np.zeros((5, 3))
        v = np.eye(3)[1]
        points[:, 2] = np.array([0., .004, .008, .0125, .056])*.001
        target, item = refresh.refresh(*points[:4], v, 2.)
        self.assertTrue(item['outward'])
        self.assertLessEqual(np.linalg.norm(target), .0000125+1e-12)
        self.assertLessEqual(np.linalg.norm(target+.002*v), .002+1e-12)
        error = float(np.linalg.norm(target-points[4])*1000)
        item.update(original_drift_mm=.056, residual_mm=error, tip_error_mm=error, tip_m=target.tolist())
        self.assertTrue(np.allclose(replay.fourth_target(points, v, item), target))
        for change in (dict(outward=False), dict(refreshed=False), dict(target_m=[0., 0., 0.]),
                       dict(tip_m=[0., 0., 0.]), dict(tip_error_mm=.05)):
            with self.assertRaises(ValueError):
                replay.fourth_target(points, v, dict(item, **change))
        points[3, 2] = .000050
        with self.assertRaises(ValueError):
            refresh.refresh(*points[:4], v, 2.)

    def test_stationary_slowing_and_reversing_do_not_engage(self):
        v = np.eye(3)[1]
        for samples in ((.001, .006, .007), (.01, .006, .007), (.01, .009, .007), (0., 0., 0.)):
            points = np.zeros((4, 3))
            points[1:, 0] = np.asarray(samples)*.001
            result, item = refresh.refresh(*points, v, 2.)
            baseline, record = motion.prior.endpoint(*points[[0, 2, 3]], v, 2.)
            self.assertTrue(np.array_equal(result, baseline))
            self.assertEqual(item, record)
        with self.assertRaises(ValueError):
            refresh.refresh(points[0], np.full(3, np.nan), *points[2:], v, 2.)

    def test_csv_and_summary_match(self):
        report = audit.read(motion.RESULT)
        with motion.RESULT.with_suffix('.csv').open(encoding='utf-8', newline='') as f:
            table = list(csv.DictReader(f))
        self.assertEqual(table, [{k: '' if v is None else str(v) for k, v in audit.flat_row(c).items()}
                                 for c in report['cases']])
        changed = deepcopy(report['cases'][0])
        changed['fourth']['trajectory_mm'][6] = .05
        with self.assertRaises(ValueError):
            audit.valid_row(changed)


if __name__ == '__main__':
    unittest.main()
