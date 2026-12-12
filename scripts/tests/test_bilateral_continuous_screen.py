"""Checks for the two refusal locations and the restricted unloading experiment."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task','analysis')]
import verify_bilateral_continuous_screen as screen
import verify_bilateral_last_unload_v1 as diagnostic
import run_bilateral_last_unload_v1 as run


class RefusedEndpoint(unittest.TestCase):
    def test_rejected_refresh_needs_a_measured_overshoot(self):
        points = np.zeros((34, 3))
        v = np.array([0., 1., 0.])
        points[18,1] = -.000012
        points[33,1] = .000045
        target = points[18].copy()
        item = dict(row=9, opening_frame=18, closure_frame=33, forecast_mm=.072,
                    target_m=target.tolist(), tip_m=target.tolist(), refreshed=True,
                    original_drift_mm=.045, residual_mm=.057, tip_error_mm=.057)
        error = screen.failed_endpoint(points,v,18,item,target)
        self.assertAlmostEqual(error['residual_mm'], .057)
        for change in [dict(forecast_mm=.051), dict(residual_mm=.049), dict(closure_frame=32),
                       dict(refreshed=False), dict(tip_m=v.tolist())]:
            with self.assertRaises(ValueError):
                screen.failed_endpoint(points,v,18,dict(item, **change),target)
        points[33,1] = .000030
        with self.assertRaises(ValueError):
            screen.failed_endpoint(points,v,18,dict(item,residual_mm=.042,tip_error_mm=.042,
                                                     original_drift_mm=.030),target)

    def test_both_stops_retained_in_denominator(self):
        row = dict(initial_grip=True, signal_hit=True, physical_recovery=dict(ok=True), primary='slip',
                   completed=False, released=False, multi_pass=False, continuous_pass=False,
                   closures=3, hold=dict(psm1=dict(min_deep=2), psm3=dict(min_deep=6)))
        for error in ('stale target at closure','stale before advance'):
            counts = screen.audit.tally([dict(row,rejection=error)])
            self.assertEqual(counts['scheduled'],1)
            self.assertEqual(counts['physical_recovery'],1)
            self.assertEqual(counts['continuous_pass'],0)

    def test_diagnostic_has_no_independent_inputs(self):
        b = run.manifest()
        self.assertEqual(set(b['cases']), {'nominal','unchanged',run.POSITIVE,run.NEGATIVE})
        self.assertEqual(b['cases']['unchanged'],b['cases'][run.NEGATIVE])
        self.assertEqual(b['comparison_registration'],run.base.load(run.PILOT.with_name('summary.json'))['batch_sha256'])

    def test_diagnostic_single_step_and_strict_bound(self):
        cfg = run.base.load(run.live.tension.SPEC)
        d = dict(control=cfg)
        points = dict.fromkeys(screen.ARMS, [(4,.02),(8,.03)])
        frame = dict(phase='review_7',tick=28,strain=.12)
        item = screen.prior.tension.decision(dict(cfg,max_step_mm=.005),'feedback',.009,.12)
        item.update(step=354,step_limit_mm=.005,deep={a:[dict(node=i,margin_mm=m) for i,m in pts]
                                                       for a,pts in points.items()})
        self.assertAlmostEqual(diagnostic.decision(d,item,frame,points,.009),.004)
        for change in [dict(after_mm=.0), dict(step_limit_mm=.025), dict(delta_mm=-.006)]:
            with self.assertRaises(ValueError):
                diagnostic.decision(d,dict(item,**change),frame,points,.009)
        with self.assertRaises(ValueError):
            diagnostic.decision(d,item,dict(frame,tick=25),points,.009)


if __name__ == '__main__':
    unittest.main()
