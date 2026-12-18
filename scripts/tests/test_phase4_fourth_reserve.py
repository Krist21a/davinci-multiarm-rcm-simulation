"""Optical allocation is fixed before scoring. Keep all 32 candidates including refusals."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_fourth_reserve as study
from phase4_fourth_reserve import read,sha


class FourthReserve(unittest.TestCase):
    def test_full_grid_and_ties(self):
        rows = [dict(error='refused') for _ in range(32)]
        with self.assertRaisesRegex(ValueError,'fraction grid'):
            study.choose(rows)
        for i in (0,10,15,31):
            rows[i] = dict(start_mm=.2,end_mm=.2)
        rows[31] = dict(start_mm=.39,end_mm=.1)
        self.assertEqual(study.choose(rows),dict(furthest=31,middle=10,minimax=15,product=15))
        with self.assertRaisesRegex(ValueError,'fraction grid'):
            study.choose(rows[:-1])
        rows[0] = dict(start_mm=.41,end_mm=.12)
        with self.assertRaisesRegex(ValueError,'out of bounds'):
            study.choose(rows)

    def test_keep_both_failures(self):
        with self.assertRaisesRegex(ValueError,'incomplete comparison'):
            study.summarize({})

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'d19b04f767c0199affde7dfb14a86addce8122cdc93d847d3e1a81f8807eaa34')
        self.assertEqual(sha(root/'lock.json'),'ccc0a5fbbf560dabdb2b3fe7da23fdefa394e784597870535a49a5921a833040')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual(report['eligible'],[])
        self.assertFalse(report['authority'] or report['qualification'])
        for result in report['stats'].values():
            self.assertEqual(result['furthest']['robust'],4)
            self.assertFalse(result['minimax']['passed'] or result['product']['passed'])
