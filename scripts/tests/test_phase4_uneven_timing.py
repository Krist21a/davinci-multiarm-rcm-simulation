"""The crossed histories change only the commanded time of the first twelve recovery pairs."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_uneven_timing as study
from phase4_uneven_timing import HOME,ROOT,read,sha


class UnevenTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = HOME/study.ID
        cls.cfg = read(cls.p/'start.json')
        cls.rows = read(cls.p/'scores.json')

    def test_only_first_block_shifts(self):
        a = np.zeros((234,2,3,4))
        a[61:85] = np.repeat(np.arange(1.,13.),2)[:,None,None,None]
        a[85:] = a[84]
        b = a.copy()
        b[61:86] = a[60:85]
        x = study.cross(a,b)
        np.testing.assert_array_equal(x['ideal_415'],b)
        np.testing.assert_array_equal(x['measured_414'],a)
        self.assertEqual(x['ideal_415'][61,0,0,3],0.)
        self.assertEqual(x['measured_414'][61,0,0,3],1.)
        for i in (62,85):
            changed = a.copy()
            changed[i] += .5
            with self.assertRaises(Exception):
                study.cross(changed,b)

    def test_archived_controls_and_seals(self):
        p,cfg = self.p,self.cfg
        s = read(p/'summary.json')
        self.assertEqual(sha(p/'summary.json'),'d96eaab05a3821679a538603929696b94dcafedcf5e5b461203458a9d8f5b7c5')
        self.assertEqual(sha(p/'scores.json'),s['scores'])
        self.assertEqual(sha(p/'lock.json'),s['lock'])
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        self.assertEqual(sha(HOME/study.prior.ID/'summary.json'),cfg['parent'])
        self.assertEqual(sha(HOME/study.parent.baseline.ID/'summary.json'),cfg['control'])
        self.assertEqual(cfg['levels'],read(study.trial.SPEC)['levels_um'])
        for k,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/k),h)
        report = study.summarize(self.rows,cfg)
        self.assertEqual(report,{k:s[k] for k in report})
        self.assertEqual((s['comparisons'],s['controls']),(16,8))
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])

    def test_reject_modified_profiles(self):
        n = 'probe_1_0'
        for key in study.MODES:
            row = deepcopy(self.rows[n])
            row['profiles'][key]['dead'] = [[0,1]]
            row['profiles'][key]['exact'] = True
            with self.subTest(key=key),self.assertRaises(Exception):
                study.validate(n,self.cfg['levels'][n],row)


if __name__=='__main__':
    unittest.main()
