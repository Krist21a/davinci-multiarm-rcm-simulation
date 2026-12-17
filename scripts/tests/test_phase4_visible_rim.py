"""Only a single intact rim can recover a missing width measurement."""
import numpy as np
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_visible_rim_replay as study
from phase4_visible_rim_replay import HOME,ROOT,read,sha


class VisibleRim(unittest.TestCase):
    def test_fixed_comparison(self):
        folder = HOME/study.ID
        plan = read(folder/'start.json')
        self.assertEqual(plan,study.registration())
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin)
        self.assertEqual(sha(folder/'lock.json'),'65b1c07809ec4e656b9fd683c32ea1bb76222571c615aa8fe83cb9673736f3fe')
        self.assertEqual(read(folder/'lock.json')['start'],sha(folder/'start.json'))
        self.assertEqual(sha(folder/'summary.json'),'aa48c20e9585f84786478b02c95432041234ed9a6e44812874f49e909d7c3a2e')
        rows = read(folder/'scores.json')
        summary = study.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(summary,lock=sha(folder/'lock.json'),
                                                         scores=sha(folder/'scores.json')))
        self.assertEqual([summary[k] for k in ('frames','unchanged','verified','negative')],[18,16,2,4])
        self.assertFalse(summary['authority'] or summary['qualification'] or summary['new_cuts'])
        self.assertTrue(summary['passed'])
        bad = deepcopy(rows)
        attempts = [v for case in bad.values() for v in case.values() if 'negative' in v]
        attempts[0]['negative'] = 1
        with self.assertRaises(ValueError):
            study.summarize(bad)

    def test_both_or_neither_are_ineligible(self):
        rim = study.rim
        right = np.zeros(111)
        right[-18:] = 12
        self.assertEqual(rim.visible(right),('right',12.))
        self.assertEqual(rim.visible(right[::-1]),('left',12.))
        for wrong in (np.zeros(111),right+right[::-1],right[:-1],np.full(111,np.nan)):
            with self.assertRaises(rim.Unreadable):
                rim.visible(wrong)
        for width in (0,7,8,19):
            right[-1] = width
            with self.assertRaises(rim.Unreadable):
                rim.visible(right)


if __name__=='__main__':
    unittest.main()
