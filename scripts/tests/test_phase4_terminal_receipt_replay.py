"""No endpoint credit for a physical cut that also severed a side connection."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_terminal_receipt_replay as study
from phase4_terminal_receipt_replay import HOME,ROOT,read,sha


class TerminalReceiptReplay(unittest.TestCase):
    def test_fixed_comparison(self):
        folder = HOME/study.ID
        plan = read(folder/'start.json')
        self.assertEqual(plan,study.registration())
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin)
        self.assertEqual(sha(folder/'lock.json'),'5e9ff623a86d84e9465fadccebf5c36b748a3e9e04a7ca552d10abd4b4a10c1a')
        self.assertEqual(read(folder/'lock.json')['start'],sha(folder/'start.json'))
        self.assertEqual(sha(folder/'summary.json'),'5ccd0e300e0887112278afded7b572307762d459de225e3af33a4188d7354632')
        rows = read(folder/'scores.json')
        summary = study.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(summary,lock=sha(folder/'lock.json'),
                                                         scores=sha(folder/'scores.json')))
        self.assertEqual(summary['consistent'],4)
        self.assertEqual(summary['stale_rejected'],12)
        self.assertEqual(summary['chosen'],'split')
        self.assertEqual(summary['ranks'],{'restage':[3,3],'split':[4,4],'shorten':[3,3]})
        self.assertFalse(summary['authority'] or summary['qualification'] or summary['new_cuts'])
        for item in rows.values():
            trial = item['split']
            self.assertTrue(trial['intact'] and trial['aligned'])
            self.assertEqual(trial['tests'][0]['lost'],18)
            self.assertFalse(trial['tests'][0]['off_centre'])
        bad = deepcopy(rows)
        next(iter(bad.values()))['split']['tests'][0]['lost'] = 19
        with self.assertRaises(ValueError):
            study.summarize(bad)


if __name__=='__main__':
    unittest.main()
