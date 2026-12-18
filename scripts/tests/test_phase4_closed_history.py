"""Changing a single control trace must invalidate the unloaded-to-park reconstruction."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_closed_history as study
from phase4_closed_history import read,sha


class ClosedHistory(unittest.TestCase):
    def test_scheduled_topology_only(self):
        src = study.adapter()
        self.assertNotIn('assert(count==10)',src)
        self.assertEqual(src.count('tissueStep()'),1)
        self.assertLess(src.index('for i,pose in ipairs(poses)'),src.index('s.alive=false'))
        self.assertLess(src.index('s.alive=false'),src.index('tissueStep()'))
        self.assertIn('if i==196 or i==300 then',src)
        self.assertIn('assert(count==2*(stop-first))',src)
        self.assertIn('assert(count==10)',study.TEMPLATE.read_text(encoding='utf8'))

    def test_discrepancies_cannot_pass(self):
        rows = {}
        for case in study.CASES:
            n = 353 if case in study.prior.KEYS else 128
            rows[case] = dict(steps=n,first=None,alarms=[],node_mm=0.,slip_mm=0.,transfer_mm=0.,matched=2*n)
        self.assertTrue(study.summarize(rows)['passed'])
        k = study.CASES[-1]
        for key,value in [('steps',127),('matched',255),('slip_mm',.01),('node_mm',.02),
                          ('transfer_mm',.04),('alarms',['tear'])]:
            self.assertFalse(study.summarize({**rows,k:{**rows[k],key:value}})['passed'])
        del rows[k]
        with self.assertRaises(ValueError):
            study.summarize(rows)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'273457047f4bd7ebabe8c2f8d8c2c3a4f575c6c94456b1d811d70a6ec2eb4a5c')
        self.assertEqual(sha(root/'lock.json'),'dd0786d968d39ac9d5b8dd06dfd0d25dfb4ada4663680120a5fb50c1f33e039c')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertTrue(report['passed'])
        self.assertEqual((report['steps'],report['matched']),(2277,4554))
        self.assertLess(report['worst_mm'],1.e-6)
        self.assertFalse(report['authority'] or report['qualification'])
