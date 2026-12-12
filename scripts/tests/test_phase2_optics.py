"""Optical estimate, authority and prefix coverage checks without a running simulator."""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'vision', 'analysis')]
import run_phase2_optics as run
import verify_phase2_optics as audit


class PixelFootprint(unittest.TestCase):
    @staticmethod
    def example():
        origin, direction, opening = np.zeros(3), np.array([-.6, .8, 0.]), np.array([.8, .6, 0.])
        return run.parent.v7.perception.WorkChart(7, origin, direction, opening, origin, np.array([0., 0., .06]))

    def test_camera_depth_and_axis_determine_the_lower_limit(self):
        g = self.example()
        new, delta = run.optics.candidate(g, 1000.)
        self.assertAlmostEqual(delta, .000042, places=12)
        np.testing.assert_allclose(new.limit, g.limit-delta*g.direction, atol=1e-15)
        for attr in ('front', 'aim', 'opening', 'direction'):
            self.assertIs(getattr(g, attr), getattr(new, attr))
        for n in (6, 7, 8):
            self.assertAlmostEqual(run.optics.candidate(replace(g, prefix_mm=n), 500.)[1], 2*delta)
        flipped = replace(g, direction=-g.direction)
        self.assertAlmostEqual(run.optics.candidate(flipped, 1000.)[1], delta)

    def test_missing_early_invalid_charts(self):
        self.assertEqual(run.optics.candidate(None, 1000.), (None, 0.))
        g = self.example()
        first = replace(g, prefix_mm=5)
        self.assertIs(run.optics.candidate(first, 800.)[0], first)
        for item in (replace(g, prefix_mm=9), replace(g, direction=np.zeros(3)),
                     replace(g, limit=-g.limit), replace(g, limit=np.full(3, np.nan))):
            with self.assertRaises(ValueError):
                run.optics.candidate(item, 900.)
        for f in (0., np.inf, -1.):
            with self.assertRaises(ValueError):
                run.optics.candidate(g, f)


class OpticalInterlock(unittest.TestCase):
    def setUp(self):
        self.io = Mock()
        self.io.report = dict(mode='control', captures=dict(frame={}), clearances=[], input=dict(first_mm=3))
        self.io.optics.phase = 'frame'
        self.io.safe.return_value = True
        self.io.closed.return_value = False
        self.world = run.World(self.io, 9, audit.model())
        v, h = np.eye(3)[1], np.eye(3)[0]
        r = np.column_stack((h, np.cross(v, h), v))
        bounds = [run.parent.v7.sweep_projection(r@p, run.parent.v7.unit(r@a), np.zeros(3), v)
                  for p, a in self.world.model.blade_local()]
        tip = np.array([0., 0., .06])
        # Construct a 15 micrometre positive margin before the 30 micrometre image correction.
        limit = tip+(max(bounds)+.0003+.000070+.000015)*v
        self.chart = run.parent.v7.perception.WorkChart(7, tip, v, h, tip, limit)
        self.io.capture.return_value = SimpleNamespace(rgb=None, depth=None, far=1., focal=1000.,
                                                       tip=tip, jaw=v, hinge=h, tick=3, R=np.eye(3), t=np.zeros(3))

    def test_sweep_interlock_refuses_before_sending_closure(self):
        with patch.object(run.parent, 'observe', return_value=(self.chart, 'primary')):
            p = self.world.work(False, 7)
        self.assertAlmostEqual(self.io.report['captures']['frame']['pixel_m'], .000030)
        with self.assertRaisesRegex(run.parent.v7.Refused, 'sweep envelope'):
            self.world.close(p)
        self.io.cut.assert_not_called()
        self.assertAlmostEqual(self.io.report['clearances'][0]['room_m'], -.000015)

    def test_observation_mode_keeps_the_unmodified_limit(self):
        self.io.report['mode'] = 'observe'
        with patch.object(run.parent, 'observe', return_value=(self.chart, 'primary')):
            p = self.world.work(False, 7)
        self.assertAlmostEqual(self.world.sweep_room(p), .000015)
        self.assertFalse(self.io.report['captures']['frame']['applied'])

    def test_marker_loss_does_not_fall_back_to_geometric_scoring(self):
        self.io.capture.return_value.tip = None
        with patch.object(run.parent, 'observe', return_value=(self.chart, 'primary')):
            with self.assertRaisesRegex(run.parent.v7.Refused, 'missing chart or optical marker'):
                self.world.current(self.world.work(False, 7))
        self.io.work_estimate.assert_called_once_with(None)
        self.io.move.assert_not_called()
        self.io.cut.assert_not_called()


class Evidence(unittest.TestCase):
    def setUp(self):
        self.grid = dict(mode='observe', cases={'a': dict(work_yaw_deg=2.9), 'b': dict(work_yaw_deg=3.1)})
        self.cases = []
        for name, slot in self.grid['cases'].items():
            rows = [dict(prefix=n, closed=closed, valid=True, raw_mm=.08, candidate_mm=.06, pixel_mm=.02,
                         bank_mm=.1, sha256=f'{name}_{n}_{closed}') for n in (6, 7, 8) for closed in (False, True)]
            gates = dict(mechanics=True, isolation=True, agreement=True, optical_limit=False)
            self.cases.append(dict(name=name, late=rows, verified=False, gates=gates, **slot))

    def test_calibration_is_not_a_verified_completion(self):
        result = audit.summarize(self.cases, self.grid)
        self.assertTrue(result['qualified'])
        self.assertEqual(result['verified'], 0)
        self.assertEqual(result['bank_only_above'], 12)
        self.assertFalse(audit.summarize(self.cases, dict(self.grid, mode='control'))['qualified'])

    def test_missing_exposure_or_angle_denies_coverage(self):
        row = self.cases[0]['late'][0]
        row['valid'] = False
        result = audit.summarize(self.cases, self.grid)
        self.assertEqual(result['late_missing'], 1)
        self.assertFalse(result['qualified'])
        row['valid'] = True
        row['closed'] = True
        self.assertFalse(audit.summarize(self.cases, self.grid)['qualified'])
        with self.assertRaises(ValueError):
            audit.summarize(self.cases[:1], self.grid)

    def test_limit_and_refusal_count(self):
        row = self.cases[0]['late'][0]
        row['candidate_mm'] = audit.LIMIT
        self.assertTrue(audit.summarize(self.cases, self.grid)['qualified'])
        row['candidate_mm'] = np.nextafter(audit.LIMIT, np.inf)
        self.assertFalse(audit.summarize(self.cases, self.grid)['qualified'])
        row['candidate_mm'] = -.01
        result = audit.summarize(self.cases, self.grid)
        self.assertEqual(result['candidate']['under'], 1)
        self.cases[0]['gates']['isolation'] = False
        self.assertFalse(audit.summarize(self.cases, self.grid)['qualified'])


if __name__ == '__main__':
    unittest.main()
