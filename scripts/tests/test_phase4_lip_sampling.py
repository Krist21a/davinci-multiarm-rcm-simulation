"""Retain the lost old pose, additional native fits and both timing failures."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_lip_sampling_replay as lip
from phase4_lip_sampling_replay import sensor,read,sha


class LipSampling(unittest.TestCase):
    def test_adds_real_patch_locations_without_replacing_existing_centres(self):
        for end in [62.,74.,80.,95.,117.]:
            base = np.linspace(4.,end-6.,16)
            samples = sensor.levels(end)
            self.assertTrue(np.all(np.isin(base,samples)))
            self.assertEqual(len(np.unique(samples)),19)
            np.testing.assert_array_equal(samples[-6::2],(base[-4:-1]+base[-3:])*.5)
        for end in [40.,120.,np.inf,np.nan]:
            with self.assertRaises(ValueError):
                sensor.levels(end)

    def test_new_patch_refusal_does_not_inherit_neighbouring_values(self):
        def probe(*args):
            level = args[-1]
            if level==sensor.levels(74.)[-2]:
                raise ValueError('bad extra sample')
            return np.array([-level/8.,-.35]),0.,650,.50
        pixels = (None,None,None,None,[0.,0.,74.])
        with patch.object(sensor.bent,'skin_pixels',return_value=(pixels,None)), \
                patch.object(sensor.bent,'point_at',side_effect=probe) as arm:
            with self.assertRaisesRegex(ValueError,'bad extra sample'):
                sensor.section(None,None,np.zeros(3),np.eye(3),.3,dict(lateral=.05),{})
        self.assertEqual(arm.call_count,18)

    def test_both_locks_and_all_prior_outcomes(self):
        root = lip.HOME
        s = read(root/'estimates/summary.json')
        self.assertEqual(sha(root/'estimates/summary.json'),'3a2bf58162e668328ccb58b4eb80a0e9055c99f7c9d56f1c3affa413552a4b50')
        self.assertEqual(sha(root/'estimates/scores.json'),s['scores'])
        self.assertEqual(s['plan'],sha(lip.SPEC))
        for folder,key in [('optical','optical'),('estimates','lock')]:
            path = root/folder
            self.assertEqual(sha(path/'lock.json'),s[key])
            self.assertEqual(sha(path/'start.json'),read(path/'lock.json')['start'])
            self.assertEqual(list(read(path/'lock.json')['files']),list(lip.SLOTS))
        start = read(root/'optical/start.json')
        self.assertEqual(start['protocol'],read(lip.SPEC))
        self.assertEqual(read(root/'estimates/start.json'),dict(optical=s['optical']))
        for path,pin in start['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        self.assertTrue(s['retrospective'])
        self.assertFalse(s['online'] or s['closure_authority'] or s['qualification'] or s['new_families'])
        self.assertFalse(read(lip.transfer.HOME/'estimates/summary.json')['passed'])

    def test_all_material_estimates_and_delay_windows(self):
        root = lip.HOME/'estimates'
        data,s = read(root/'scores.json'),read(root/'summary.json')
        report = lip.summarize(data)
        self.assertTrue(all(s[k]==v for k,v in report.items()))
        self.assertTrue(s['spatial'] and s['ok']==18)
        self.assertFalse(s['temporal'] or s['passed'] or s['incorrect'])
        refs = [lip.bent.HOME,lip.transfer.HOME]
        cal = read(sensor.bent.CAL)
        for group,ref in zip(data.values(),refs,strict=True):
            old = read(ref/'estimates/scores.json')['rows']
            for r,prior in zip(group['rows'],old,strict=True):
                self.assertEqual(r['sha256'],prior['sha256'])
                self.assertEqual(r['material'],prior['material'])
                self.assertEqual(r['angle']['state'],'compatible')
                self.assertLessEqual(max(r['blade_ms'],r['angle']['ms']),200.)
                self.assertTrue(r['ok'] and r['compatible'] and r['stage']['error_mm']<.05)
                self.assertLess(max(r['assisted'][k+'_mm'] for k in ('tip','target','vector')),.05)
                chart = r['chart']
                curve = np.array(chart['curve_mm'])
                self.assertEqual(curve.shape,(21,2))
                v,h,length = sensor.bent.along_curve(curve,cal['arc_mm'])
                np.testing.assert_allclose([v-.1,h,length],[*chart['local_mm'][1:],chart['arc_mm']])
                self.assertGreater(chart['margin_mm'],0.)
            timing = group['timing']
            self.assertEqual(timing['first_violation_tick'],9)
            self.assertLess(max(timing['errors_mm'][:9]),.05)
            self.assertGreater(timing['errors_mm'][-1],.05)
        self.assertEqual(s['groups']['view_5']['raw_false_compatible'],1)
        self.assertEqual(s['groups']['view_7']['raw_ok'],9)


if __name__=='__main__':
    unittest.main()
