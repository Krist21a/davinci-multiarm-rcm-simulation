"""The projected wall must be visible in this shutter and on both sides."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_rim_profile_replay as trial
from phase4_rim_profile_replay import HOME, read, sha, camera

sensor = camera.sensor


class NaturalWall(unittest.TestCase):
    def setUp(self):
        self.ref = SimpleNamespace(x=350.,y=350.,angle=.45,depth=.14)
        y,x = np.ogrid[-350:350,-350:350]
        c,s = math.cos(self.ref.angle),math.sin(self.ref.angle)
        self.u = c*x+s*y
        self.d = s*x-c*y

    def scene(self,left=12.,right=12.):
        rgb = np.zeros((700,700,3),np.uint8)
        rgb[(self.d>=0)&(self.d<100.)] = [220,105,126]
        rgb[(self.d>=100.)&(self.d<100.+np.where(self.u<0,left,right))] = [155,60,78]
        return rgb,np.full(self.d.shape,.13,np.float32),np.ones(self.d.shape,bool)

    def test_half_thickness_shift_at_fixed_column(self):
        thickness = []
        for width in [12.,14.]:
            value,bins = sensor.thickness(*self.scene(width,width),self.ref)
            self.assertAlmostEqual(value,width*.13/.14,delta=.12)
            self.assertGreaterEqual(min(bins),8)
            thickness.append(value)
        change = thickness[1]-thickness[0]
        offsets = [-1.,4.9]
        revised = sensor.centre(self.ref,offsets,change)
        project = lambda off:sensor.bearing.ray(self.ref,off)*sensor.bearing.FOCAL
        step = project(revised)-project(offsets)
        np.testing.assert_allclose(step,[0.,change/(2.*math.cos(self.ref.angle)),0.],atol=1.e-10)

    def test_missing_skin_inconsistent_walls_or_invalid_depth_stop_the_read(self):
        for args in [(12.,0.),(14.,12.)]:
            with self.assertRaises(ValueError):
                sensor.thickness(*self.scene(*args),self.ref)
        rgb,z,valid = self.scene()
        valid[self.u<0] = False
        with self.assertRaises(ValueError):
            sensor.thickness(rgb,z,valid,self.ref)
        rgb[self.d<100.] = 0
        with self.assertRaises(ValueError):
            sensor.thickness(rgb,z,np.ones_like(valid),self.ref)

    def test_changed_model_or_an_unknown_input_cannot_supply_an_offset(self):
        geometry = camera.calibration()
        with patch.object(camera,'PIN','0'*64),self.assertRaises(ValueError):
            camera.calibration()
        with patch.object(sensor.blade,'observe') as base:
            self.assertEqual(sensor.observe(None,None,None,None,dict(geometry,layer_mm=.61)),
                             dict(observed=False))
            base.assert_not_called()
            base.return_value = dict(observed=False)
            self.assertEqual(sensor.observe(None,None,None,None,geometry),dict(observed=False))
        with self.assertRaises(ValueError):
            sensor.centre(self.ref,[-1.,4.9],float('nan'))


class RimReceipts(unittest.TestCase):
    def test_joint_result_meets_both_limits_without_replacing_blade_failure(self):
        self.assertEqual(sha(HOME/'precision.json'),'e519bb6e81301640ba6d9263aea5cdca34551c3f1269da90185089ea0d1d6953')
        report = read(HOME/'precision.json')
        self.assertEqual(report['joint'],sha(HOME/'joint.json'))
        self.assertFalse(report['online'] or report['qualification'] or report['closure_authority'])
        self.assertTrue(report['posthoc'] and report['passed'])
        self.assertEqual(report['new_families'],0)
        lock = read(HOME/'joint.json')
        with trial.protocol() as scorer:
            self.assertEqual(lock['sources'],scorer.sources())
            self.assertEqual(lock['fit'],sha(HOME/'fit.json'))
            self.assertEqual(lock['off_axis'],sha(HOME/'lock.json'))
            self.assertEqual(read(HOME/'lock.json')['start'],sha(HOME/'predict-start.json'))
            for name,dest in {'off_axis':trial.ID,**trial.PILOTS}.items():
                folder = HOME.parent/dest
                group = report['groups'][name]
                self.assertEqual(sha(folder/'summary.json'),group['summary'])
                summary = read(folder/'summary.json')
                if name=='off_axis':
                    rows = [v for s in summary['slots'] for v in s['calls']]
                    self.assertEqual(len(rows),32)
                    previous = read(trial.calibration.OLD/'summary.json')
                    original = [v for s in previous['slots'] for v in s['calls']]
                    self.assertEqual(sum(r['vector_mm']>=.05 for r in original),13)
                    self.assertEqual([r['tip_mm'] for r in rows],[r['tip_mm'] for r in original])
                else:
                    self.assertEqual(lock['pilots'][name],sha(folder/'lock.json'))
                    self.assertEqual(sha(folder/'start.json'),read(folder/'lock.json')['start'])
                    self.assertEqual(sha(folder/'scores.json'),summary['scores'])
                    self.assertEqual(sha(folder/'components.json'),group['components'])
                    self.assertEqual(summary['entries'],32)
                    self.assertEqual(summary['digests'],160)
                    self.assertLessEqual(summary['timing']['max_ms'],200.)
                    cases = read(folder/'scores.json')
                    rows = [r for s in cases.values() for r in s['rows']]
                    self.assertEqual(len(rows),128)
                    old = read(HOME.parent/scorer.old.PILOTS[name]/'scores.json')
                    self.assertEqual([v['actual_mm'] for s in old.values() for v in s['rows']],
                                     [v['actual_mm'] for v in rows])
                self.assertTrue(summary['passed'])
                for k,v in scorer.precision(rows,summary['passed'],len(rows)).items():
                    self.assertEqual(group[k],v)
                self.assertEqual(group['within_50um'],len(rows))
                self.assertTrue(all(r['observed'] and r['supported'] and 0.<r['reserved_mm']<=r['actual_mm']
                                    and r['axis_deg']<=3. for r in rows))
        self.assertEqual(trial.earlier.HOME,trial.calibration.OLD)


if __name__=='__main__':
    unittest.main()
