"""No promotion of a late wide reading without common performance and intact controls."""
import numpy as np
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_bank_frontier_replay as study
from phase4_bank_frontier_replay import HOME,ROOT,read,sha


class BankFrontier(unittest.TestCase):
    def test_window(self):
        bank = study.worker.bank
        plane = bank.Plane(np.zeros((512,512),dtype=np.float32))
        self.assertIsInstance(plane[224,384],np.float32)
        self.assertEqual(plane[224:736,384:896].shape,(512,512))
        for indices in ((223,384),(224,383),(736,384),(224,896)):
            with self.assertRaises(bank.Unreadable):
                plane[indices]
        with self.assertRaises(bank.Unreadable):
            bank.locate(np.zeros((512,512,3),dtype=np.uint8),plane.pixels)

    def test_fixed_comparison(self):
        folder = HOME/study.ID
        plan = read(folder/'start.json')
        self.assertEqual(plan,study.registration())
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin)
        self.assertEqual(sha(folder/'lock.json'),'fc3f1bd5d07e898f592aa2af346e555f5b663aa297aa54dd50f5813b4d160e46')
        self.assertEqual(read(folder/'lock.json')['start'],sha(folder/'start.json'))
        self.assertEqual(sha(folder/'summary.json'),'728ca19df0924588860254bae4a260ffad3886c379095d952c85ca6a5cd7b53d')
        rows = read(folder/'scores.json')
        summary = study.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(summary,lock=sha(folder/'lock.json'),
                                                         scores=sha(folder/'scores.json')))
        self.assertEqual(summary['cases'],4)
        self.assertEqual(summary['rejected'],12)
        self.assertEqual(summary['selected'],'mouth_middle')
        self.assertTrue(summary['passed'])
        self.assertFalse(summary['authority'] or summary['qualification'] or summary['new_cuts'])
        self.assertEqual(summary['ranks']['mouth_middle']['covered'],3)
        self.assertLess(summary['ranks']['mouth_middle']['worst'],.26)
        bad = deepcopy(rows)
        bad[study.SLOTS[0]]['rejected'] = 2
        with self.assertRaises(ValueError):
            study.summarize(bad)


if __name__=='__main__':
    unittest.main()
