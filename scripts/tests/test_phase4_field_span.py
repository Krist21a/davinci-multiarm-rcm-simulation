"""Two noise realizations must distinguish actual support width from the number of visible pixels."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_span as study
from phase4_field_span import HOME,ROOT,read,sha

PIN = '0ec030632c15dafd5e795c97e948d725cbcd512c29364a6857a12346f6646065'
D = HOME/study.ID


class FarEdge(unittest.TestCase):
    def test_width(self):
        item = read(D/'summary.json')
        self.assertEqual(sha(D/'summary.json'),PIN)
        self.assertEqual(item['scores'],sha(D/'scores.json'))
        for k,v in item['inputs'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        rows = read(D/'scores.json')['rows']
        report = study.summarize(rows)
        self.assertEqual(report,{k:item[k] for k in report})
        self.assertEqual(report['views'],12)
        self.assertEqual(report['failures'],4)
        self.assertFalse(report['authority'] or report['qualification'] or report['independent_trials'])
        for label,values in report['missing'].items():
            self.assertTrue(label.startswith(study.SLOTS[2]+'/'))
            self.assertEqual(len(values),2)
            for v in values:
                self.assertFalse(v['axis'])
                self.assertGreater(v['coverage'],.82)
                self.assertLess(v['extended'],360)

    def test_rejected_overclaim(self):
        rows = read(D/'scores.json')['rows']
        for k in ('axis','prefix','digest'):
            changed = deepcopy(rows)
            a,b = [v[study.SLOTS[2]]['field_2'] for v in changed.values()]
            a[k] = {'axis':True,'prefix':5,'digest':b['digest']}[k]
            with self.assertRaises(ValueError):
                study.summarize(changed)
