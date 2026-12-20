"""Paired challenge accounting, native depths, two-sided motion and immutable optical evidence."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_pooled_return_audit as joined
from phase4_pooled_return_audit import HOME,ROOT,sha,read,prior,banks,eye


class ReturnTests(unittest.TestCase):
    def records(self,module,pin):
        folder = HOME/module.ID
        summary = read(folder/'summary.json')
        self.assertEqual(sha(folder/'summary.json'),pin)
        self.assertEqual(summary['lock'],sha(folder/'lock.json'))
        self.assertEqual(summary['scores'],sha(folder/'scores.json'))
        self.assertEqual(read(folder/'lock.json')['start'],sha(folder/'start.json'))
        for path,digest in read(folder/'start.json')['inputs'].items():
            self.assertEqual(sha(ROOT/path),digest)
        self.assertFalse(summary['authority'] or summary['qualification'] or summary['independent_trials'])
        return read(folder/'scores.json'),summary

    def test_rigid_translation_and_reflection(self):
        for mode in eye.bank.MODES:
            value = eye.bank.estimate([.2,-.2],[.2,.2],.9,mode)
            for v in value.values():
                np.testing.assert_allclose(v['rows'],0.,atol=1.e-10)
            a = eye.bank.estimate([.1,.2],[.3,-.1],.9,mode)
            b = eye.bank.estimate([.2,.1],[.1,-.3],.9,mode)
            np.testing.assert_allclose(a['left']['rows'],b['right']['rows'],atol=1.e-10)
            np.testing.assert_allclose(a['right']['rows'],b['left']['rows'],atol=1.e-10)
            self.assertAlmostEqual(a['full']['mm'],.3)

    def test_no_interpolation_across_missing_depth(self):
        n = np.array([0.,0.,1.])
        base = n*.13
        with patch.object(eye.eye,'endpoint',return_value=None):
            self.assertIsNone(eye.eye.intersection(None,base,n))
        with patch.object(eye.eye,'endpoint',return_value=base):
            self.assertTrue(eye.eye.align(None,None,base,np.zeros(3),n)['accepted'])
        with patch.object(eye.eye,'endpoint',side_effect=lambda img,uv: base if img else None):
            self.assertFalse(eye.eye.align(False,True,base,np.zeros(3),n)['accepted'])

    def test_relative_motion_is_not_loaded_support(self):
        data,s = self.records(banks,'bd5ffb4dbcbccfdd828556f3c53bfdf75d30654403977ad8941911a798afffb2')
        cfg = read(HOME/banks.ID/'start.json')
        self.assertEqual(banks.summarize(data,cfg)['groups'],s['groups'])
        t = s['groups']['all']
        self.assertEqual((t['n'],t['unique'],t['histories'],t['adverse_loaded']),(24,18,16,13))
        z = t['scores']['monotone']['span']['extended']
        self.assertEqual((z['false_relative'],z['false_loaded']),(0,5))
        sample = data[joined.study.ID]['probe_2_0'][joined.POST]['observation']
        self.assertTrue(eye.channels(sample,True))
        self.assertFalse(eye.channels(sample,False))
        sample['fits']['monotone']['extended']['wide_texture']['right']['action'] = 'dispersion'
        self.assertFalse(eye.channels(sample,True))
        with self.assertRaises(ValueError):
            banks.summarize(data,cfg)

    def test_row_wise_rejections_and_uniqueness(self):
        data,s = self.records(prior,'5ed969e4eb185a847dc1c3ab8c616c8fd8ecc801792f391f70449b925508db78')
        self.assertEqual(prior.summarize(data)['groups'],s['groups'])
        t = s['groups']['all']
        self.assertEqual((t['n'],t['unique'],t['geometries']),(52,33,28))
        self.assertEqual(t['results']['loaded_inner'],dict(valid=28,normal=18,false=2))
        v = data[joined.study.ID]['probe_3_0'][joined.POST]['references']['loaded']['tests']['inner']
        rows = v['stations']
        self.assertTrue(eye.eye.reduce_rows(rows)['normal'])
        rows[0]['match'] = rows[1]['match']
        self.assertFalse(eye.eye.reduce_rows(rows)['distinct'])
        with self.assertRaises(ValueError):
            prior.summarize(data)

    def test_missing_wide_or_false_admission_blocks_candidate(self):
        data,s = self.records(joined,'dde95c342efae3562164ce0c2f20cd9889006d07faa1a1bc695c50eb7772b2e7')
        out = joined.summarize(data)
        self.assertTrue(out['screen'])
        self.assertEqual(out['groups'],s['groups'])
        t = out['groups']['all']
        self.assertEqual((t['n'],t['adverse'],t['paired']),(52,16,24))
        self.assertEqual(t['results']['accepted'],dict(positive=10,false=1))
        self.assertEqual(t['results']['joint'],dict(positive=4,false=0))
        self.assertEqual(t['results']['candidate'],dict(positive=2,false=0))
        x = data[joined.study.ID]['probe_2_0'][joined.POST]
        x['actual']['right']['action'] = 'overstretch_veto'
        self.assertFalse(joined.summarize(data)['screen'])
        x['wide'] = None
        with self.assertRaises(ValueError):
            joined.summarize(data)
