"""Audit the open WORK distance independently of cut counts and controller state."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_open_distance_check_v2 as check
import phase4_open_channel as camera

eye = check.sensor
NEW = ROOT/'validation/task/phase4_open_distance_v2'


class OpenDistance(unittest.TestCase):
    def test_separate_fits_and_preserved_failure(self):
        self.assertEqual(check.registration(),check.read(NEW/'start.json'))
        self.assertEqual(check.sha(NEW/'scoring.json'),check.sha(check.OLD/'scoring.json'))
        for d,pin,expected in [(check.OLD,'acf7c0f7dbceae6bbff09d6a0fa7f9ee6d4fa6bc4a707788065719f331aa6c4f',(False,4,1,27,27)),
                               (NEW,'fe929116c91261752e102d121401961cb2af3f38d878c4a3a7365006e764b5fb',(True,0,0,32,20))]:
            report = check.read(d/'summary.json')
            self.assertEqual(pin,check.sha(d/'summary.json'))
            self.assertEqual(report['fit'],check.sha(d/'fit.json'))
            self.assertEqual(report['lock'],check.sha(d/'lock.json'))
            self.assertEqual(check.read(d/'lock.json')['start'],check.sha(d/'predict-start.json'))
            for key in ('start','scoring','geometry'):
                self.assertEqual(check.read(d/'fit.json')[key],check.sha(d/(key+'.json')))
            self.assertTrue(report['posthoc'])
            self.assertFalse(report['online'] or report['qualification'] or report['closure_authority'])
            self.assertEqual(tuple(report[k] for k in
                ('passed','overestimate','exhausted','supported','above_50um')),expected)
            self.assertEqual(len(report['slots']),8)
            for slot in report['slots']:
                self.assertEqual([c['station'] for c in slot['calls']],[3,5,7,9])
                for c in slot['calls']:
                    self.assertTrue(c['observed'])
                    self.assertAlmostEqual(c['predicted_mm']-.10,c['reserved_mm'])
                    self.assertEqual(0. < c['reserved_mm'] <= c['actual_mm'], c['supported'])

    def test_bearing_changes_reconstructed_range(self):
        mount = camera.calibration()['mount']
        pivot = np.array(mount['pivot_m'])
        radius = mount['radius_m']
        points = []
        for x in (1150.,1200.,1250.):
            ref = SimpleNamespace(x=x,y=530.,angle=.46)
            ray = eye.ray(ref,mount['centre_px'])
            point = eye.intersect(ray,pivot,radius)
            self.assertAlmostEqual(np.linalg.norm(point-pivot),radius)
            self.assertAlmostEqual(point[0]/point[2],ray[0])
            points.append(point)
        self.assertGreater(np.ptp(np.array(points)[:,2]),.0005)
        for radius_bad in (0.,float('nan'),.01):
            with self.assertRaises(ValueError):
                eye.intersect(ray,pivot,radius_bad)

    def test_wrong_surface_depth_or_extra_calibration_refused(self):
        mount = camera.calibration()['mount']
        ref = SimpleNamespace(x=1200.,y=530.,angle=.46)
        ray = eye.ray(ref,mount['centre_px'])
        point = eye.intersect(ray,np.array(mount['pivot_m']),mount['radius_m'])
        reading = dict(edge_m=point.tolist(), tip_m=(point-[0.,0.,.006]).tolist(), axes=np.eye(3)[[0,2]].tolist())
        self.assertAlmostEqual(eye.recover(ref,reading,mount)['along_mm'],6.)
        with self.assertRaises(ValueError):
            eye.recover(ref,dict(reading,edge_m=point+[0.,0.,.000251]),mount)
        with self.assertRaises(ValueError):
            eye.recover(ref,reading,dict(mount,station=3))

    def test_lost_open_support_cannot_reuse_tip_alone(self):
        tip = [0.,0.,.13]
        single = dict(jaw='open',tip_m=tip,front_m=None,chart=None,landmark=None)
        with patch.object(camera,'BASE',return_value=deepcopy(single)), \
             patch.object(eye,'observe',return_value=dict(observed=False)):
            with self.assertRaises(ValueError):
                camera.observe((None,)*3,({},{}),{})
        with patch.object(camera,'BASE',return_value=deepcopy(single)), \
             patch.object(eye,'observe',return_value=dict(observed=True,tip_m=tip)):
            result = camera.observe((None,)*3,({},{}),{})
            self.assertTrue(result['distance']['observed'])
            self.assertTrue(all(result[k] is None for k in ('chart','front_m','landmark')))
        with patch.object(eye.original,'observe',return_value=dict(observed=False)):
            self.assertEqual(eye.observe(None,None,None,{},camera.calibration()),dict(observed=False))


if __name__ == '__main__':
    unittest.main()
