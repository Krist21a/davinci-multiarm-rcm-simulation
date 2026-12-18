"""Check empirical wall scatter and protect the original decisions."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_third_wall as study
from phase4_third_wall import read,sha


class ObservedPlane(unittest.TestCase):
    def test_metric_dispersion(self):
        a = np.array([0.,0.,1.])
        x = np.zeros((36,3))
        x[:,2] = .14 + np.linspace(-.0005,.0005,36)
        r = study.spread(x,a)
        self.assertAlmostEqual(r['sigma_mm'],np.std(x[:,2],ddof=1)*1000./6.)
        for broken in (x[:23],x*np.nan,np.zeros_like(x)):
            with self.assertRaises(ValueError):
                study.spread(broken,a)

    def test_veto_preserved(self):
        rows = read(study.HOME/study.ID/'scores.json')
        case = next(r for r in rows.values() if r)
        case['tests'][0].update(plane=False,spread=True)
        with self.assertRaisesRegex(ValueError,'lost veto'):
            study.summarize(rows)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'9a1cc3d4815cae8d0f2dabe550dde08a2a4587d4ae874579ae7e726727b207f5')
        self.assertEqual(sha(root/'lock.json'),'7f425d64afadf48ae35e8d050572ce2649d7a45a699fadc4ca8f4b761d3b4345')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['views'],report['invalid'],report['all_views']['inside']),(80,84,47))
        self.assertEqual(report['methods']['plane']['false_accepts'],1)
        self.assertEqual(report['methods']['spread']['lost'],3)
        self.assertFalse(any(m['eligible'] for m in report['methods'].values()))
        self.assertFalse(report['authority'])
