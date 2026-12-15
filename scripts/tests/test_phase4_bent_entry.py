"""Curved length checks, image boundaries and the retained unsafe estimate."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_bent_entry_replay as replay
from phase4_bent_entry_replay import sensor,read,sha,sag


class CentrelineTests(unittest.TestCase):
    def setUp(self):
        self.cal = sensor.calibration()[0]
        self.lengths = self.cal['arc_mm']
        self.path = np.column_stack([-np.linspace(0.,self.lengths[1],18),np.zeros(18)])

    def test_interpolate_along_surface_and_preserve_normal_sign(self):
        goal,full = self.lengths
        np.testing.assert_allclose(sensor.along_curve(self.path,self.lengths),[-goal,0.,full])
        for angle in [-.09,.09]:
            path = self.path[:,0,None]*np.array([np.cos(angle),np.sin(angle)])
            v,z,length = sensor.along_curve(path,self.lengths)
            np.testing.assert_allclose([v,z,length],[-goal*np.cos(angle),-goal*np.sin(angle),full])

    def test_invalid_sections_cannot_extrapolate_a_target(self):
        for idx,point in [(0,[.001,0.]),(4,[-1.,0.]),(5,[-3.4,np.nan]),
                          (8,[-5.4,.5]),(-1,[-12.2,0.])]:
            altered = self.path.copy()
            altered[idx] = point
            with self.assertRaises(ValueError):
                sensor.along_curve(altered,self.lengths)
        with self.assertRaises(ValueError):
            sensor.along_curve(self.path[:-2],self.lengths)
        # A valid overall length does not justify an inferred endpoint past the observed strip.
        with self.assertRaises(ValueError):
            sensor.along_curve(self.path[:14].tolist()+[[-9.,0.],[-10.,0.],self.path[-1]],self.lengths)

    def test_edge_adjustment_only_along_a_unique_supported_tangent(self):
        far = np.array([-.012,.009,.139])
        centre = far+[.000061,.000009,0.]
        origin,shift = sensor.fixed_rim(far,np.eye(3),[centre,far+[.001,0.,0.]])
        self.assertAlmostEqual(shift,.061)
        np.testing.assert_allclose(origin,far+[.000061,0.,0.])
        for anchors in [[centre,centre],[far+[0.,.000026,0.],far+[.000101,0.,0.]],
                        [centre,far+[0.,np.nan,0.]]]:
            with self.assertRaises(ValueError):
                sensor.fixed_rim(far,np.eye(3),anchors)

    def test_lip_and_valid_depth_are_indispensable(self):
        from phase4_plain_read import Datum
        ref = Datum(1210.,532.,.453,21.,.139)
        rgb = np.empty((1440,1920,3),np.uint8)
        z = np.full((1440,1920),.135,np.float32)
        valid = np.ones(z.shape,bool)
        y,x = np.ogrid[300:600,1100:1400]
        d = np.sin(ref.angle)*(x-ref.x)-np.cos(ref.angle)*(y-ref.y)
        rgb[:] = [219,110,125]
        with self.assertRaises(ValueError):
            sensor.skin_pixels((rgb,z,valid),ref)
        rgb[300:600,1100:1400][d>90.] = [155,62,76]
        rgb[300:600,1100:1400][d>102.] = 0
        pixels,rim = sensor.skin_pixels((rgb,z,valid),ref)
        self.assertGreater(rim.sum(),700)
        valid[:] = False
        with self.assertRaises(ValueError):
            sensor.skin_pixels((rgb,z,valid),ref)


class RetrospectiveChecks(unittest.TestCase):
    def setUp(self):
        self.home = replay.HOME
        self.s = read(self.home/'estimates/summary.json')
        self.scores = read(self.home/'estimates/scores.json')

    def test_calibration_and_both_seals(self):
        s = self.s
        self.assertEqual(sha(self.home/'estimates/summary.json'),'c686325ec5ac6558e14e195791d344293f7401413cd541acee571f6903feb260')
        self.assertEqual(sha(self.home/'estimates/scores.json'),s['scores'])
        self.assertEqual(sha(sag.trial.HOME/'estimates/summary.json'),s['source'])
        self.assertEqual(sha(sag.trial.HOME/'finish.json'),s['capture'])
        self.assertEqual(sha(replay.CAL),sensor.PIN)
        reference = read(replay.CAL)
        self.assertEqual(reference['plan'],sha(replay.SPEC))
        self.assertEqual(len(reference['lengths_mm']),8)
        np.testing.assert_array_equal(np.median(reference['lengths_mm'],axis=0),reference['arc_mm'])
        self.assertEqual(reference['preload'],sha(sag.entry.archive.PROOF/'summary.json'))
        self.assertEqual(reference['optical'],sha(sag.entry.reference.HOME/'optical/lock.json'))
        for name,field in [('optical','optical'),('estimates','lock')]:
            folder = self.home/name
            seal = read(folder/'lock.json')
            self.assertEqual(sha(folder/'lock.json'),s[field])
            self.assertEqual(seal['start'],sha(folder/'start.json'))
            self.assertEqual(list(seal['files']),[sag.SLOT])
        start = read(self.home/'optical/start.json')
        self.assertEqual(start['protocol'],read(replay.SPEC))
        self.assertEqual(start['prior'],read(sag.trial.HOME/'optical/start.json'))
        for path,h in start['sources'].items():
            self.assertEqual(sha(ROOT/path),h,path)
        self.assertEqual(read(self.home/'estimates/start.json'),dict(optical=s['optical']))
        self.assertTrue(s['retrospective'])
        self.assertFalse(s['new_families'] or s['online'] or s['qualification'] or s['closure_authority'])

    def test_compare_all_nine_with_original_and_reproduce_curve(self):
        before = read(sag.trial.HOME/'estimates/scores.json')
        self.assertEqual(before['support'],self.scores['support'])
        rows = self.scores['rows']
        self.assertEqual(sum(r['ok'] for r in before['rows']),2)
        result = sag.summarize(rows)
        self.assertTrue(all(self.s[k]==v for k,v in result.items()))
        self.assertEqual((result['ok'],result['false_compatible'],result['unknown']),(8,1,0))
        self.assertEqual(result['status'],'FAIL')
        self.assertFalse(result['passed'])
        for old,row in zip(before['rows'],rows,strict=True):
            for key in ('key','sha256','angle','material','command_um','step','arms_mm'):
                self.assertEqual(old[key],row[key])
            item = row['comparison']
            self.assertEqual((item['previous_ok'],item['previous_issue']),(old['ok'],old['blade_issue']))
            chart = item['chart']
            v,h,length = sensor.along_curve(chart['curve_mm'],read(replay.CAL)['arc_mm'])
            np.testing.assert_allclose([v-.1,h,length],[*chart['local_mm'][1:],chart['arc_mm']])
            self.assertGreaterEqual(chart['min_samples'],530)
            self.assertLess(chart['max_scatter_mm'],.85)
            self.assertLessEqual(row['blade_ms'],200.)
            self.assertTrue(row['compatible'] and row['angle']['ok'])
            self.assertLess(row['measurement']['target_mm'],.05)
            self.assertLess(row['measurement']['tip_mm'],.05)
            if row['key']=='005_work':
                self.assertGreater(row['measurement']['vector_mm'],.05)
                self.assertGreater(row['stage']['error_mm'],.05)
                self.assertFalse(row['ok'])
            else:
                self.assertLess(row['measurement']['vector_mm'],.05)
                self.assertLess(row['stage']['error_mm'],.05)
                self.assertTrue(row['ok'])


if __name__=='__main__':
    unittest.main()
