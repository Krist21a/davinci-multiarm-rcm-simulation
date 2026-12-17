"""No promotion of a late wide reading without common performance and intact controls."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_late_wide_replay as study
from phase4_late_wide_replay import HOME,ROOT,read,sha


class LateWide(unittest.TestCase):
    def test_fixed_comparison(self):
        folder = HOME/study.ID
        plan = read(folder/'start.json')
        self.assertEqual(plan,study.registration())
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin)
        self.assertEqual(sha(folder/'lock.json'),'c9bc09203cf791c09a951a1d0fd75d59d28b4baf9ef9cd4eab8f84a8aa690c32')
        self.assertEqual(read(folder/'lock.json')['start'],sha(folder/'start.json'))
        self.assertEqual(sha(folder/'summary.json'),'a4d7ae34d09891f4f245bce7deed4ac54ba2f10cab27c3a0fe598b14b5f68893')
        rows = read(folder/'scores.json')
        summary = study.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(summary,lock=sha(folder/'lock.json'),
                                                         scores=sha(folder/'scores.json')))
        self.assertEqual(summary['observations'],4)
        self.assertEqual(summary['settings'],217)
        self.assertEqual(summary['eligible'],0)
        self.assertIsNone(summary['selected'])
        self.assertFalse(summary['passed'] or summary['authority'] or summary['qualification'])
        bad = deepcopy(rows)
        bad[study.SLOTS[0]]['candidates'][0][1] = 7.
        with self.assertRaises(ValueError):
            study.summarize(bad)


if __name__=='__main__':
    unittest.main()
