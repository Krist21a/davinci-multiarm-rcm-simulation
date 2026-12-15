"""The WORK blade estimate must respond to the shutter and refuse missing optical support."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_blade_profile_replay as study
from phase4_blade_profile_replay import HOME, read, sha, camera

sensor = camera.sensor


class BladeProfile(unittest.TestCase):
    def setUp(self):
        self.model = np.array(camera.calibration()['profile'])
        self.tip = np.array([-12.2,11.,132.5])

    def projected(self,tip):
        rows = np.zeros((sensor.ROWS,5))
        y = np.arange(563.,458.,-1.)
        values = sensor.project(self.model,tip,y)
        rows[sensor.FIT] = np.column_stack([values[:,:2],y,values[:,2],values[:,1]-values[:,0]])
        return rows

    def test_synthetic_translations_follow_current_measurements(self):
        for direction in np.eye(3):
            for shift in (-.08,.08):
                truth = self.tip+direction*shift
                estimate,rms = sensor.register(self.model,self.projected(truth),self.tip*.001)
                np.testing.assert_allclose(estimate,truth*.001,atol=1.e-9,rtol=0.)
                self.assertLess(max(rms),1.e-5)

    def test_wrong_depth_shape_and_initial_position_are_vetoed(self):
        for column,amplitude in [(0,2.),(1,-2.),(3,1.)]:
            rows = self.projected(self.tip)
            rows[10:101:2,column] += amplitude
            with self.assertRaises(ValueError):
                sensor.register(self.model,rows,self.tip*.001)
        with self.assertRaises(ValueError):
            sensor.register(self.model,self.projected(self.tip),(self.tip+[0,0,.4])*.001)
        with self.assertRaises(ValueError):
            sensor.register(self.model[::-1],self.projected(self.tip),self.tip*.001)

    def test_gaps_and_invalid_depth_are_not_filled(self):
        ref = SimpleNamespace(x=300.,y=400.)
        rgb = np.zeros((600,600,3),np.uint8)
        rgb[210:390,331:351] = [110,120,139]
        z = np.full((600,600),.131,np.float32)
        mask = np.ones(z.shape,bool)
        rows = sensor.sections(rgb,z,mask,ref)
        self.assertEqual(rows.shape,(119,5))
        self.assertEqual(rows[sensor.FIT,4].sum(),2100)
        mask[315,341] = False
        with self.assertRaises(ValueError):
            sensor.sections(rgb,z,mask,ref)
        mask[315,341] = True
        rgb[315,341] = 0
        with self.assertRaises(ValueError):
            sensor.sections(rgb,z,mask,ref)

    def test_rejection_cannot_fall_back_to_the_initial_tip(self):
        rough = dict(jaw='open',tip_m=[0.,0.,.131],front_m=None,chart=None,landmark=None)
        with patch.object(camera.previous,'BASE',return_value=rough), \
             patch.object(sensor,'observe',return_value={'observed':False}):
            with self.assertRaises(ValueError):
                camera.observe((None,)*3,({},{}),camera.calibration())
        with patch.object(camera,'PIN','0'*64), self.assertRaises(ValueError):
            camera.calibration()
        with patch.object(sensor.flanks,'observe') as prior:
            wrong = dict(camera.calibration(),station=3)
            self.assertEqual(sensor.observe(None,None,None,{},wrong),dict(observed=False))
            prior.assert_not_called()

    def test_precision_counts_a_miss_or_exact_limit_as_failure(self):
        valid = dict(observed=True,tip_mm=.049,vector_mm=.049)
        for bad in (dict(observed=False),dict(valid,tip_mm=.05),dict(valid,vector_mm=.05)):
            result = study.precision([valid,bad],True,2)
            self.assertEqual(result['within_50um'],1)
            self.assertFalse(result['passed'])
        self.assertFalse(study.precision([valid],False,1)['passed'])
        with self.assertRaises(ValueError):
            study.precision([valid],True,2)


class ReplayReceipts(unittest.TestCase):
    def test_original_failure_and_corrected_pilot_depth(self):
        self.assertEqual(sha(HOME/'precision.json'),'656b04d069101ab52b507ac1701a18b29e7188177c9adcc307b0a61c9db76b10')
        report = read(HOME/'precision.json')
        self.assertFalse(report['passed'] or report['online'] or report['closure_authority'] or report['qualification'])
        self.assertTrue(report['posthoc'])
        self.assertEqual(report['joint'],sha(HOME/'joint.json'))
        lock = read(HOME/'joint.json')
        self.assertEqual(lock['sources'],study.sources())
        self.assertEqual(lock['off_axis'],sha(HOME/'lock.json'))
        self.assertEqual(read(HOME/'lock.json')['start'],sha(HOME/'predict-start.json'))
        before = report['groups']['off_axis']
        self.assertEqual(before['summary'],sha(HOME/'summary.json'))
        rows = [v for c in read(HOME/'summary.json')['slots'] for v in c['calls']]
        self.assertEqual(study.precision(rows,True,32),{k:v for k,v in before.items() if k!='summary'})
        self.assertEqual((before['tip_outside'],before['vector_outside'],before['within_50um']),(0,13,19))
        for (name,dest),count in zip(study.PILOTS.items(),(16,22),strict=True):
            folder = HOME.parent/dest
            group = report['groups'][name]
            self.assertEqual(sha(folder/'summary.json'),group['summary'])
            self.assertEqual(sha(folder/'lock.json'),lock['pilots'][name])
            self.assertEqual(sha(folder/'start.json'),read(folder/'lock.json')['start'])
            self.assertEqual(sha(folder/'scores.json'),read(folder/'summary.json')['scores'])
            self.assertEqual(sha(folder/'components.json'),group['components'])
            old = read(folder/'components.json')
            self.assertEqual(len(old),128)
            high = [r for r in old if r['prior_over']]
            self.assertEqual(len(high),count)
            self.assertEqual(group['baseline']['prior_over']['depth_largest'],count)
            self.assertTrue(all(np.argmax(np.abs(r['old_tip_um']))==2 and r['new_within'] for r in high))
            self.assertTrue(group['passed'])
            self.assertEqual(group['within_50um'],128)
            self.assertTrue(all(v['observed'] and v['supported'] and max(v['tip_mm'],v['vector_mm'])<.05
                                for c in read(folder/'scores.json').values() for v in c['rows']))


if __name__=='__main__':
    unittest.main()
