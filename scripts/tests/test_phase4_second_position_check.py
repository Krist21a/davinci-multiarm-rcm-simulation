"""Bind the executed second closure and the parked support comparison to sealed records."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_second_position_check as placement
import phase4_return_support as support
from phase4_second_position_check import HOME,read,sha


class SecondAndReturn(unittest.TestCase):
    def evidence(self,module,pin):
        path = HOME/module.ID
        self.assertEqual(sha(path/'summary.json'),pin)
        self.assertEqual(sha(path/'start.json'),read(path/'lock.json')['start'])
        self.assertEqual(read(path/'start.json'),module.registration())
        rows = read(path/'scores.json')
        self.assertEqual(read(path/'summary.json'),dict(module.summarize(rows),
                      scores=sha(path/'scores.json'),lock=sha(path/'lock.json')))
        return rows

    def test_actual_second(self):
        # Offline clones have the small receipts, not the external sensor volume.
        with patch.object(placement.exp,'OUT',placement.ARCHIVE):
            rows = self.evidence(placement,'52cd905a9723b582789e65cec68af93c6ea1a4adf815b0c048b23815bd2ba49d')
        altered = deepcopy(rows)
        case = next(v for v in altered['plans'].values() if v)
        case['actual']['newly_dead_edges'] += 1
        with self.assertRaises(ValueError):
            placement.summarize(altered)
        missing = deepcopy(rows)
        missing['plans'][next(k for k,v in rows['plans'].items() if v)] = {}
        with self.assertRaises(ValueError):
            placement.summarize(missing)
        wrong = deepcopy(rows)
        sample = next(pair for pair in wrong['views'].values() if pair)
        sample[1]['digest'] = sample[0]['digest']
        with self.assertRaises(ValueError):
            placement.summarize(wrong)
        result = next(v for v in rows['plans'].values() if v)['results'][placement.exp.METHOD]
        result['registration']['sources'][1] = result['registration']['sources'][0]
        with self.assertRaises(ValueError):
            placement.summarize(rows)

    def test_stationary_returns(self):
        rows = self.evidence(support,'999b2c9c363a1816a5636dbd9925fb7065b905e156345442ca7cf47a69a8527b')
        altered = deepcopy(rows)
        case = next(v for v in altered.values() if 'fourth_park' in v)
        case['fourth_park']['digest'] = case['fourth_post']['digest']
        with self.assertRaises(ValueError):
            support.summarize(altered)
        records = next(v for v in rows.values() if 'third_park' in v)
        records['third_park']['tick'] += 1
        with self.assertRaises(ValueError):
            support.summarize(rows)

    def test_missing_column_stays_missing(self):
        points = np.zeros((4,4,3))
        points[2,2,2] = .14
        other = points.copy()
        other[2,2,0] = .0004
        other[1,3,2] = .13
        xyz = np.zeros((14,24,3))
        result = support.compare(dict(xyz=points),dict(xyz=other),xyz,xyz)
        self.assertEqual(list(result),['14'])
        self.assertEqual(result['14']['rows'],[6])
        self.assertAlmostEqual(result['14']['measured_mm'][0],.4)
        self.assertEqual(result['14']['material_mm'],[0.])
