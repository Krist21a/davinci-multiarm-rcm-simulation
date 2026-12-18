"""Only unambiguous transverse evidence can support a missing post-park pull observation."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import run_phase4_relax_probe_v9 as exp

route = exp.test.route
sensor = route.optical.reader


def receipt(delta=1.4):
    a = np.zeros((4,4,3))
    a[:,:,2] = .13
    a[:,2,0] = .012
    b = a.copy()
    b[:,0,0] = .001*delta
    u = [1.,0.,0.]
    m = sensor.span(a,b,u)
    return dict(u=u,chord=u,result=dict(reference=a.tolist(),current=b.tolist(),guarded=m,corner=m,
                chord=m,jaw_mm=delta,corner_mm=delta,jaw=dict(valid=True)))


def hd(delta=None):
    m = sensor.missing() if delta is None else receipt(delta)['result']['guarded']
    return dict(measurement=m,facts=dict(pairs={'1-14':len(m['rows'])}))


class TransverseRecoveryTests(unittest.TestCase):
    def test_fresh_schedule_unchanged_protection(self):
        batch = exp.inputs()
        previous = exp.prior.inputs()
        self.assertEqual(batch['closed_stage']['seed_base'],4241208)
        for key in ('station','probes','joint','controllers','cases','shutter','explicit_ranges'):
            self.assertEqual(previous[key],batch[key])
        self.assertIs(exp.Trial.close_once,exp.previous.Trial.close_once)
        self.assertIs(exp.Trial.load,exp.previous.Trial.load)
        self.assertIs(exp.optics,exp.previous.optics)
        self.assertIs(route.live,exp.audit.replay.live)
        self.assertIs(route.live,exp.live.s.live)
        self.assertEqual([v.scenario for v in exp.live.conditions(batch).values()],['nominal','relax_large']*2)
        np.testing.assert_array_equal(route.optical.K,exp.study.K)
        self.assertEqual(route.optical.SCALE,exp.study.SCALE)

    def test_width_recomputed_from_measured_stations(self):
        original = hd()
        first = receipt()
        current = route.select(original,first)
        self.assertEqual(current['mode'],'transverse')
        self.assertEqual(current['baseline'],hd())
        event = dict(reply=dict(current=current))
        action,value,mad = exp.audit.optical.observed(event)
        self.assertEqual(action,'would_pull')
        self.assertAlmostEqual(value,1.4)
        self.assertEqual(mad,0.)
        first['result']['current'][2][0][2]=0.
        with self.assertRaisesRegex(ValueError,'unsupported'):
            route.select(original,first)
        first = receipt()
        first['result']['jaw']['valid']=False
        with self.assertRaisesRegex(ValueError,'independent'):
            route.select(original,first)

    def test_no_new_pass_or_reversal_of_alarm(self):
        for baseline in (hd(),hd(-.4),dict(hd(),measurement=dict(action='dispersion'))):
            self.assertEqual(route.select(baseline,receipt(0.))['measurement'],baseline['measurement'])
        self.assertEqual(route.select(hd(-.4),receipt())['measurement'],hd(-.4)['measurement'])
        for original,second in ((hd(0.),receipt()),(hd(.4),receipt(0.))):
            self.assertEqual(route.select(original,second)['measurement'],sensor.missing())
        self.assertEqual(route.select(hd(0.),receipt(0.))['mode'],'baseline')
        self.assertEqual(route.select(hd(.5),receipt(.6))['measurement'],hd(.5)['measurement'])

    def test_missing_reference_or_late_command(self):
        with self.assertRaisesRegex(ValueError,'loaded axes'):
            route.combined(None,[np.zeros(1)],dict(digest='stale'))
        trial = object.__new__(exp.Trial)
        with self.assertRaisesRegex(ValueError,'channel'):
            trial.measure_recovery(8,None)
