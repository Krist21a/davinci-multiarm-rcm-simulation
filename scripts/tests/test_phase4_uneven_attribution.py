"""Mechanical attribution must preserve the original optical control and the untouched side."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_uneven_attribution as study
from phase4_uneven_attribution import HOME,ROOT,sha,read


class UnevenAttributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = HOME/study.ID
        cls.cfg = read(cls.p/'start.json')
        cls.rows = read(cls.p/'scores.json')
        cls.archive = read(HOME/study.parent.ID/'scores.json')

    def test_unmodified_opposite_side(self):
        for mode in study.MODES:
            raw = [.911,1.484]
            a = 1. if mode in ('left','both') else raw[0]
            b = 1.5 if mode in ('right','both') else raw[1]
            v = study.substitute(raw,[1000,1500],mode)
            self.assertEqual(v['mm'],[a,b])
            self.assertEqual(v['moves'],{'independent':[a,b-.1]})
            self.assertFalse(v['authority'])
            self.assertEqual(raw,[.911,1.484])
        for x in ([1.51,.9],[1.,float('nan')],[.5,1.]):
            with self.assertRaises(Exception):
                study.substitute(x,[1000,1500],'left')

    def test_seals_and_controls(self):
        p,cfg = self.p,self.cfg
        s = read(p/'summary.json')
        self.assertEqual(sha(p/'summary.json'),'2863f7675142345e4e3942914c8451bceb1f01f21040e46b68af5e201e74e2f4')
        self.assertEqual(sha(p/'scores.json'),s['scores'])
        self.assertEqual(sha(p/'lock.json'),s['lock'])
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        self.assertEqual(sha(HOME/study.parent.ID/'summary.json'),cfg['parent'])
        for k,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/k),h)
        self.assertEqual(cfg['levels_um'],read(study.trial.SPEC)['levels_um'])
        report = study.summarize(self.rows,cfg,self.archive)
        self.assertEqual(report,{k:s[k] for k in report})
        self.assertEqual(report['comparisons'],16)
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        self.assertEqual(self.rows['probe_1_0']['visual']['extra'],[[10,11],[11,34],[11,35]])

    def test_reject_changed_edges_or_comparison(self):
        for k,v in [('extra',[]),('exact',True),('mm',[1.,1.5]),('after',False),('min_kept',2)]:
            rows = deepcopy(self.rows)
            rows['probe_1_0']['visual'][k] = v
            with self.subTest(k=k),self.assertRaises(Exception):
                study.summarize(rows,self.cfg,self.archive)
        changed = deepcopy(self.rows)
        changed['probe_1_0']['right']['travel_mm'][0] += .03
        with self.assertRaises(Exception):
            study.summarize(changed,self.cfg,self.archive)


if __name__=='__main__':
    unittest.main()
