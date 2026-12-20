"""Reversal diagnostics must not be treated as independent fourth-stroke trials."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_rim_reversal as audit
from phase4_rim_reversal import HOME,ROOT,sha,read

PIN = 'fc0ff3ad8c73b3a8fac3ff43a1cbb3ca2913c9d7701a3dc5d4671f0f664fc1c4'
FOLDER = HOME/audit.ID


class ReversalTests(unittest.TestCase):
    def test_archive_and_repeated_motion_histories(self):
        p = FOLDER
        r = read(p/'summary.json')
        spec = read(p/'start.json')
        self.assertEqual(sha(p/'summary.json'),PIN)
        self.assertEqual(r['scores'],sha(p/'scores.json'))
        self.assertEqual(r['lock'],sha(p/'lock.json'))
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        self.assertEqual(spec['slots'],audit.schedule())
        for src,digest in spec['inputs'].items():
            self.assertEqual(sha(ROOT/src),digest)
        for g,(raw,summary) in spec['archives'].items():
            self.assertEqual(sha(HOME/g/'lock.json'),raw)
            self.assertEqual(sha(HOME/g/'field/summary.json'),summary)
        scores = read(p/'scores.json')
        self.assertEqual(r,dict(audit.summarize(scores),lock=r['lock'],scores=r['scores']))
        self.assertFalse(r['authority'] or r['qualification'] or r['independent_trials'])
        groups = r['groups']
        self.assertEqual([v['n'] for v in groups.values()],[77,20,49,8])
        self.assertEqual([v['histories'] for v in groups.values()],[57,3,47,7])
        self.assertEqual(groups['excursion']['adverse_loaded'],37)
        self.assertEqual(groups['excursion']['metrics']['shaft']['n'],0)
        self.assertEqual(groups['stationary']['metrics']['joint']['n'],20)
        self.assertEqual(groups['returned']['adverse_loaded'],0)
        self.assertEqual(groups['returned']['metrics']['shaft']['n'],5)
        self.assertEqual(groups['returned']['metrics']['joint']['n'],0)

    def test_incomplete_slot_cannot_be_dropped_or_extended(self):
        scores = read(FOLDER/'scores.json')
        seq = scores['phase4_bank_stress_v1'][audit.SLOTS[0]]
        self.assertEqual(len(seq),1)
        first = seq.pop()
        with self.assertRaises(ValueError):
            audit.summarize(scores)
        seq.extend([first,first])
        with self.assertRaises(ValueError):
            audit.summarize(scores)

    def test_endpoint_cannot_exceed_recorded_excursion(self):
        scores = read(FOLDER/'scores.json')
        row = scores['phase4_peak_return_v1'][audit.SLOTS[0]][-1]
        row['endpoint_mm'][0] = 1.+row['max_mm'][0]
        with self.assertRaises(ValueError):
            audit.summarize(scores)


if __name__=='__main__':
    unittest.main()
