"""No promotion of a late wide reading without common performance and intact controls."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_late_lattice_replay as study
from phase4_late_lattice_replay import HOME,ROOT,read,sha


class LateLattice(unittest.TestCase):
    def test_fixed_comparison(self):
        folder = HOME/study.ID
        plan = read(folder/'start.json')
        self.assertEqual(plan,study.registration())
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin)
        self.assertEqual(sha(folder/'lock.json'),'c08fce5a14757e298a0ccc8bcf784eeb8f739f0c203b60145b299c8b5e595f16')
        self.assertEqual(read(folder/'lock.json')['start'],sha(folder/'start.json'))
        self.assertEqual(sha(folder/'summary.json'),'a3d80fe0a0bb179787b1827b598425ce5a1773f4fb6fb879cfd3c0f378129466')
        rows = read(folder/'scores.json')
        summary = study.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(summary,lock=sha(folder/'lock.json'),
                                                         scores=sha(folder/'scores.json')))
        self.assertEqual(summary['observations'],4)
        self.assertEqual(summary['settings'],320)
        self.assertEqual(summary['eligible'],0)
        self.assertIsNone(summary['selected'])
        self.assertFalse(summary['passed'] or summary['authority'] or summary['qualification'])
        bad = deepcopy(rows)
        bad[study.SLOTS[0]]['candidates'].pop()
        with self.assertRaises(ValueError):
            study.summarize(bad)


if __name__=='__main__':
    unittest.main()
