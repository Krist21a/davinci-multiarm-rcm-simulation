"""Whole-camera response, missing depths, complete traces and paired refusals."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_native_balance as study
from phase4_native_balance import sha,read


class NativeCameraResponse(unittest.TestCase):
    def test_whole_camera_no_narrow(self):
        rgb = np.repeat(np.arange(256,dtype=np.uint8)[None,:,None],3,axis=2)
        z = np.arange(256,dtype=np.float32)[None,:]/1000
        original = (rgb.copy(),z.copy())
        for i,setting in enumerate(study.SETTINGS):
            a,b = study.Response(setting,.3).sample((rgb,z),object())
            self.assertIs(b,z)
            self.assertTrue((np.diff(a.astype(int),axis=1)>=0).all())
            c,d = study.Response(setting,.15).sample((rgb,z),None)
            self.assertTrue(np.array_equal(c,a))
            self.assertTrue(np.array_equal(d,np.where(z>=.15,0.,z)))
            self.assertTrue((d[:,:150]==z[:,:150]).all())
            if i==0:
                np.testing.assert_array_equal(a,rgb)
        for a,b in zip(original,(rgb,z)):
            np.testing.assert_array_equal(a,b)
        with self.assertRaises(ValueError):
            study.Response(study.SETTINGS[0],.14)
        with self.assertRaises(ValueError):
            study.Response(dict(gain=1.,balance=[1.,1.,.5]),.3)
        z[0,0] = np.nan
        with self.assertRaises(ValueError):
            study.Response(study.SETTINGS[0],.3).sample((rgb,z),None)

    def test_native_references_do_not_imply_continuation(self):
        folder = ROOT/'validation/task'/study.ID
        plan,lock,scores,report = [read(folder/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(folder/'summary.json'),'fddbf4ae124670d09f04595eac634258b8da90edd580731fe4b66515daeb02e8')
        self.assertEqual(sha(folder/'lock.json'),report['lock'])
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(sha(folder/'scores.json'),report['scores'])
        self.assertEqual(sha(study.HOME/'summary.json'),plan['parent'])
        self.assertEqual(len(lock['files']),8)
        for k,v in plan['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        self.assertEqual(plan['settings'],study.SETTINGS)
        self.assertEqual(len(study.SETTINGS),12)
        self.assertFalse(report['authority'] or report['qualification'] or report['new_families'])
        for far,items in scores.items():
            self.assertEqual(study.summary(items),report['ranges'][far])
            self.assertEqual(report['ranges'][far]['eligible'],[])
            self.assertEqual(report['ranges'][far]['late'],0)
            for item in items:
                self.assertEqual(sum(s['n'] for s in item['stages']),item['calls'])
                self.assertEqual(item['stages'][0]['n'],8)
                self.assertEqual(item['stages'][1]['n'],item['refs'])
                self.assertEqual(item['reached'],0)
                self.assertFalse(item['passed'])
            with self.assertRaises(ValueError):
                study.summary(items[:-1])
        self.assertEqual(scores['0.3'][0]['refs'],0)
        self.assertEqual(scores['0.3'][7]['refs'],6)
        self.assertEqual(scores['0.3'][7]['stages'][1]['refused'],
                         dict(missing_bilateral_entry_or_scale=3,invisible_lips_or_apex=3))
        self.assertEqual(report['ranges']['0.3']['counts'],[96,13,0,0,0])
        self.assertEqual(report['ranges']['0.15']['counts'],[96,16,8,8,0])
        self.assertEqual(report['ranges']['0.15']['most']['accurate'],4)
        for item in scores['0.15']:
            if item['stages'][3]['n']:
                self.assertEqual(item['stages'][3]['refused'],{'inconsistent review readings':2})


if __name__=='__main__':
    unittest.main()
