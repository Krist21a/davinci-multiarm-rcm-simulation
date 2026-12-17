"""No endpoint credit for a physical cut that also severed a side connection."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_chain_centring_replay as study
from phase4_chain_centring_replay import HOME,ROOT,read,sha


class Centring(unittest.TestCase):
    def test_fixed_comparison(self):
        folder = HOME/study.ID
        plan = read(folder/'start.json')
        self.assertEqual(plan,study.registration())
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin)
        self.assertEqual(sha(folder/'lock.json'),'a490cdce9674a2a5ed7efe89c08d8a034a83202ff5d1abbe14e9ad00c5007bf8')
        self.assertEqual(read(folder/'lock.json')['start'],sha(folder/'start.json'))
        self.assertEqual(sha(folder/'summary.json'),'2bd6c6ccdbb8c4a69d8d00054a27747ed09e19d9f5be61f729ee99f73c922b95')
        rows = read(folder/'scores.json')
        summary = study.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(summary,lock=sha(folder/'lock.json'),
                                                         scores=sha(folder/'scores.json')))
        self.assertEqual(summary['applicable'],2)
        self.assertEqual(summary['chosen'],'registered')
        self.assertEqual(summary['ranks']['registered'],[2,2])
        self.assertEqual(summary['ranks']['original'],[1,1])
        self.assertFalse(summary['authority'] or summary['qualification'] or summary['new_cuts'])
        name = study.exp.ID+'/'+study.SLOTS[0]
        self.assertEqual(rows[name]['original']['tests'][0]['off_centre'],[[156,180]])
        self.assertEqual(rows[name]['registered']['tests'][0]['off_centre'],[])
        bad = deepcopy(rows)
        bad[name]['original']['tests'][0]['exact'] = True
        with self.assertRaises(ValueError):
            study.summarize(bad)


if __name__=='__main__':
    unittest.main()
