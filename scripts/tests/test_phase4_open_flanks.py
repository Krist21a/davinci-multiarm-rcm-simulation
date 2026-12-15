"""Paired shoulder support is mandatory, independently of the calibrated bearing."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_open_flank_replay as replay
from phase4_open_flank_replay import read, sha, fit, camera

sensor = fit.sensor


class Surface(unittest.TestCase):
    def setUp(self):
        self.ref = SimpleNamespace(x=300.,y=150.,angle=0.,scale=22.)
        self.axis = [1.,0.,.011]
        self.rgb = np.full((300,470,3),[220,105,126],np.uint8)
        y,x = np.ogrid[:300,:470]
        self.depth = np.float32((130.+.0005*(x-300)-.11*(150-y+.5))*.001)
        self.valid = np.ones(self.depth.shape,bool)

    def estimate(self):
        return sensor.surface(self.rgb,self.depth,self.valid,self.ref,self.axis)

    def test_extrapolates_native_pixels_without_the_middle(self):
        value,counts = self.estimate()
        self.assertAlmostEqual(value,130.,places=4)
        self.assertEqual(counts,[161*4,66*4])
        self.depth[:,226:375] = np.nan
        self.assertEqual(self.estimate(),(value,counts))

    def test_requires_each_shoulder_and_depth_slope_agreement(self):
        self.valid[:,:226] = False
        with self.assertRaises(ValueError):
            self.estimate()
        self.valid[:] = True
        self.depth[:,375:] += .0008
        with self.assertRaises(ValueError):
            self.estimate()
        self.depth[:,375:] = np.nan
        with self.assertRaises(ValueError):
            self.estimate()

    def test_rejects_missing_depth_span_and_noisy_planes(self):
        side = np.arange(200)
        for inward,z in [(np.ones(200),np.full(200,130.)),
                         (side%4,np.where(side%5==0,134.,130.))]:
            with self.assertRaises(ValueError):
                sensor.shoulder(side,inward,z)

    def test_changed_calibration_and_over_limit_disagreement_fail_closed(self):
        geometry = camera.calibration()
        with patch.object(camera,'PIN','0'*64), self.assertRaises(ValueError):
            camera.calibration()
        with patch.object(sensor.bearing.original,'observe') as original:
            self.assertFalse(sensor.observe(None,None,None,None,dict(geometry,station=3))['observed'])
            original.assert_not_called()
        ref = SimpleNamespace(x=1200.,y=530.,angle=.46)
        mount = geometry['mount']
        ray = sensor.bearing.ray(ref,mount['centre_px'])
        point = sensor.bearing.intersect(ray,np.array(mount['pivot_m']),mount['radius_m'])
        reading = dict(observed=True,tip_m=(point-[0.,0.,.006]).tolist(),axes=np.eye(3)[[0,2]].tolist())
        z = 1000.*point[2]-geometry['edge_shift_mm']
        with patch.object(sensor.bearing.original,'observe',return_value=reading), \
             patch.object(sensor,'datum',return_value=ref), patch.object(sensor,'surface') as surface:
            for error,expected in [(0.,True),(.251,False),(-.251,False)]:
                surface.return_value = z+error,[720,250]
                self.assertIs(sensor.observe(None,None,None,None,geometry)['observed'],expected)
            surface.side_effect = ValueError('no support')
            self.assertEqual(sensor.observe(None,None,None,None,geometry),dict(observed=False))


class Receipts(unittest.TestCase):
    def test_preserve_failed_transfer(self):
        self.assertEqual(read(fit.HOME/'start.json'),fit.registration())
        self.assertEqual(sha(fit.HOME/'fit.json'),replay.FIT)
        self.assertEqual(sha(fit.HOME/'geometry.json'),camera.PIN)
        summary = read(fit.FAILED/'summary.json')
        self.assertFalse(summary['passed'])
        self.assertEqual((summary['entries'],summary['supported'],summary['digests']),(32,124,156))
        failed = {k:v for k,v in read(fit.FAILED/'scores.json').items() if not v['passed']}
        self.assertEqual(list(failed),['family_000/probe_2_0'])
        self.assertEqual([x['observed'] for x in next(iter(failed.values()))['rows']],[False]*4)

    def test_both_pilots_locked_and_scored_in_full(self):
        joint = fit.HOME/'pilots.json'
        self.assertEqual(sha(joint),'b31e277b046fe1590a79a7b8e6c8f6e2e840ea409bbcbb67363a4ab85079ec70')
        self.assertEqual(list(read(joint)),list(replay.PILOTS))
        pins = ['c14a8dfa9d97175815aa5f9a6d0815ca63695661f6c190dd6e43823d581595cc',
                'cda26623a368da5ac70031a0d6d7610507e5be2a3dae26673ec5ad74aa62ae50']
        for (name,dest),pin,count in zip(replay.PILOTS.items(),pins,(16,22),strict=True):
            folder = fit.HOME.parent/dest
            self.assertEqual(sha(folder/'summary.json'),pin)
            summary = read(folder/'summary.json')
            self.assertTrue(summary['passed'] and summary['posthoc'])
            self.assertFalse(summary['qualification'] or summary['online'] or summary['closure_authority'])
            self.assertEqual(summary['new_families'],0)
            self.assertEqual(summary['lock'],read(joint)[name])
            self.assertEqual(sha(folder/'lock.json'),summary['lock'])
            self.assertEqual(sha(folder/'start.json'),read(folder/'lock.json')['start'])
            start = read(folder/'start.json')
            self.assertEqual((start['pilot'],start['fit']),(name,replay.FIT))
            for k,v in start['sources'].items():
                self.assertEqual(sha(ROOT/k),v)
            self.assertEqual(sha(folder/'scores.json'),summary['scores'])
            self.assertEqual(summary['timing']['n'],160)
            self.assertLessEqual(summary['timing']['max_ms'],200.)
            self.assertEqual((summary['digests'],summary['entries'],summary['open']),(160,32,128))
            self.assertEqual((summary['overestimate'],summary['exhausted'],summary['supported']),(0,0,128))
            cases = read(folder/'scores.json')
            self.assertEqual(len(cases),32)
            rows = []
            for case in cases.values():
                self.assertTrue(case['entry'] and case['passed'])
                self.assertEqual([x['station'] for x in case['rows']],[3,5,7,9])
                rows.extend(case['rows'])
            for row in rows:
                self.assertTrue(row['observed'] and 0 < row['reserved_mm'] <= row['actual_mm'])
                self.assertLessEqual(row['depth_check_mm'],.25)
                self.assertLessEqual(row['axis_deg'],3.)
            self.assertEqual(sum(r['vector_mm']>.05 for r in rows),count)
            self.assertEqual(summary['above_50um'],count)


if __name__=='__main__':
    unittest.main()
