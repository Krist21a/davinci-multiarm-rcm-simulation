"""Check exact signed recovery and keep the two shutter roles separate."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_hold_components as study
from phase4_hold_components import read,sha


class OpticalComponents(unittest.TestCase):
    def test_identical_and_single_change(self):
        x = np.zeros((2,2,4,3))
        x[...,2] = .15
        x[:,1,:,0] = .1
        start = study.attribute(x,[x,x])
        self.assertEqual(start['components'],[0.]*8)
        for i in range(8):
            y = x.copy()
            y[i//4,(i//2)%2,:,2 if i%2 else 0] += .0001
            result = study.attribute(y,[x,x])
            expected = np.zeros(8)
            expected[i] = result['estimated']
            self.assertGreater(abs(expected[i]),1.e-7)
            np.testing.assert_allclose(result['components'],expected,atol=1.e-10)
        with self.assertRaises(ValueError):
            study.attribute(x,[x])

    def test_missing_centre_and_swapped_material(self):
        with self.assertRaises(ValueError):
            study.parts(np.zeros((2,2,4,3)))
        rows = read(study.HOME/study.ID/'scores.json')
        first = next(v for rec in rows.values() for v in rec.values())
        first['geometry'] = '0'*64
        with self.assertRaises(ValueError):
            study.summarize(rows)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'2d301e891b3201313512bba8955355ed485b52b84db6c813944123f06012f285')
        self.assertEqual(sha(root/'lock.json'),'05d36dd61e50fe257ae095d43019acbe767d8ba7c9c87006e5df0819cf63db3c')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual(report['all_views']['n'],65)
        self.assertEqual(report['refused']['n'],3)
        self.assertEqual(report['unique_states'],6)
        self.assertFalse(report['authority'])
