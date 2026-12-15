"""Optical support, profile calibration and the full post-hoc closed transfer."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_closed_span_replay as replay
from phase4_closed_span_replay import fit, read, sha, HOME
from phase4_closed_span import depth, strip


class SecondStrip(unittest.TestCase):
    def setUp(self):
        i = np.arange(depth.contour.ROWS)
        y = 719.5-1.30*depth.FOCAL/120.-(i-41)
        self.sections = np.column_stack([i*0.,50.+0.*i,y,120.04+0.*i,50.+0.*i])
        self.initial = dict(tip_m=[.0012,0.,.120],samples=1400)

    def test_original_missing_spans_do_not_contribute(self):
        self.sections[49:52,4] -= 1.
        with self.assertRaises(ValueError):
            depth.strip(self.sections)
        valid = strip(self.sections)
        self.assertEqual(valid.shape,(11,5))
        self.assertTrue((valid[:,4]==50).all())
        np.testing.assert_array_equal(valid[-1],self.sections[54])
        self.sections[52:54,4] -= 1.
        with self.assertRaises(ValueError):
            strip(self.sections)

    def test_minimum_pixels_and_finite_continuous_rows(self):
        for column,value in [(2,140.),(3,np.nan),(3,162.),(4,51.)]:
            x = self.sections.copy()
            x[45,column] = value
            with self.assertRaises(ValueError):
                strip(x)
        self.sections[:,1] = self.sections[:,4] = 28.
        with self.assertRaises(ValueError):
            strip(self.sections)

    def test_fusion_preserves_the_measured_ray(self):
        point,extra = depth.fuse(strip(self.sections),self.initial,np.zeros(8))
        self.assertAlmostEqual(point[2],120.+.04/3.)
        np.testing.assert_allclose(point/point[2],[.01,0.,1.])
        self.assertEqual((extra['rows'],extra['pixels']),(14,700))
        self.assertLess(extra['rms_mm'],.22)

    def test_refuse_inconsistent_depth_or_unsupported_projection(self):
        for column,amount in [(3,.10),(2,12.)]:
            x = self.sections.copy()
            x[:,column] += amount
            with self.assertRaises(ValueError):
                depth.fuse(strip(x),self.initial,np.zeros(8))
        x = self.sections.copy()
        x[41:55:2,3] += .32
        x[42:55:2,3] -= .32
        with self.assertRaises(ValueError):
            depth.fuse(strip(x),self.initial,np.zeros(8))

    def test_does_not_bypass_a_rejected_distal_fit(self):
        with patch.object(depth.original,'tool',side_effect=ValueError), \
                patch.object(depth,'fuse',side_effect=AssertionError),self.assertRaises(ValueError):
            depth.tool(None,None,None,None,np.zeros(8))

    def test_both_original_calibrations_are_retained(self):
        rejected = read(fit.previous.HOME/'failure.json')
        self.assertFalse(rejected['passed'])
        self.assertIsNone(rejected['coefficients'])
        self.assertEqual([k for k,v in rejected['support'].items() if not v['ok']],['fit_0/aux/009_work'])
        result = read(HOME/'fit.json')
        self.assertEqual(sha(HOME/'fit.json'),replay.camera.PIN)
        self.assertEqual(read(HOME/'start.json'),fit.registration())
        self.assertEqual(sha(HOME/'start.json'),result['start'])
        self.assertEqual(replay.camera.calibration(),result['coefficients'])
        self.assertEqual(list(result['checks']),['fit_0','fit_1'])
        for v in result['checks'].values():
            self.assertEqual([x['key'] for x in v],fit.prior.FRAMES)
            self.assertTrue(all(x['ok'] and x['error_mm']<.05 for x in v))


class JointTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.home = HOME/'replay'
        cls.scores = read(cls.home/'scores.json')
        cls.summary = read(cls.home/'summary.json')

    def test_every_group_is_sealed_and_rescored(self):
        root = self.home
        self.assertEqual(sha(root/'summary.json'),'eb5a50401d2571a7ad7d5a9097f5f3fc28ff6c519a3082ad9748cf32ce22a68a')
        start = read(root/'start.json')
        self.assertEqual(start['sources'],replay.sources())
        for k in ('lock','scores'):
            self.assertEqual(sha(root/(k+'.json')),self.summary[k])
        lock = read(root/'lock.json')
        self.assertEqual(sha(root/'start.json'),lock['start'])
        self.assertEqual(sha(root/'initial'/'lock.json'),lock['initial'])
        self.assertEqual(sha(root/'initial'/'start.json'),read(root/'initial'/'lock.json')['start'])
        self.assertEqual(list(self.scores),[*replay.INITIAL,*start['studies']])
        self.assertEqual(len(self.scores),6)
        for name,rows in self.scores.items():
            n = 64 if name==replay.prior.off else 32
            self.assertEqual(self.summary['groups'][name],replay.prior.summary(rows,n))

    def test_unsupported_and_inaccurate_cases_are_not_promoted(self):
        s = self.summary
        rows = [x for values in self.scores.values() for x in values]
        self.assertEqual(len(rows),224)
        self.assertEqual(s['digests'],223)
        missed = [(x['slot'],x['key']) for x in rows if not x['correct']]
        self.assertEqual(missed,[('view_7','aux/009_work')])
        errors = [(x['slot'],x['key']) for x in rows if x['correct'] and
                  max(x['tip_mm'],x['target_mm'],x['vector_mm'])>=.05]
        self.assertEqual(errors,[('view_3','000_work'),('family_002/probe_1_0','000_work')])
        self.assertFalse(any(s[k] for k in ('passed','new_families','online','qualification','closure_authority')))
        self.assertTrue(all(0.<=x['ms']<=200. for x in rows))


if __name__=='__main__':
    unittest.main()
