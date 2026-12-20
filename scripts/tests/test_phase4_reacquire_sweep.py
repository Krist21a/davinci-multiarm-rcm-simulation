"""Verify the native entry-edge witness against every frozen direct cut set."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_reacquire_sweep as sweep
from phase4_reacquire_sweep import ROOT,HOME,SLOTS,read,sha,cut,summarize

BASE = HOME/sweep.ID
PIN = '01a2ef59a9e9c80223e1f14a983cb1a8c5cec1f461b5139f240086f9d368dda9'


class SweepWitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = read(BASE/'start.json')
        cls.rows = read(BASE/'scores.json')
        cls.summary = read(BASE/'summary.json')
        cls.prior = read(HOME/cut.ID/'scores.json')

    def test_forensic_seals(self):
        self.assertEqual(sha(BASE/'summary.json'),PIN)
        self.assertEqual(self.cfg['comparison'],sha(HOME/cut.ID/'summary.json'))
        for f,h in self.cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        self.assertEqual(read(BASE/'lock.json'),dict(start=sha(BASE/'start.json'),
                         predictions=sha(BASE/'scores.json')))
        self.assertEqual(self.summary,dict(summarize(self.rows,self.cfg,self.prior),lock=sha(BASE/'lock.json'),
                         scores=sha(BASE/'scores.json')))
        self.assertFalse(self.summary['authority'] or self.summary['qualification'] or self.summary['independent_trials'])

    def test_corrupt_distances_direct_sets_and_motor_refusal(self):
        for key in ('radius_mm','direct','hit','closest_sector','refusal'):
            altered = deepcopy(self.rows)
            p = altered[SLOTS[1]]['recovered']['measures']
            x = p['recorded'][-1]
            if key=='radius_mm':
                x[key] = .31
            elif key=='direct':
                x[key].pop()
            elif key=='hit':
                x[key][0] = not x[key][0]
            elif key=='closest_sector':
                x[key][0] = 21
            else:
                p['recorded'] = None
            with self.assertRaises(ValueError):
                summarize(altered,self.cfg,self.prior)

    def test_entry_contact_changes_in_both_directions(self):
        s = self.summary
        self.assertEqual((s['profiles'],s['extra'],s['shared_point']),(29,4,4))
        self.assertEqual(s['point_hits'],dict(control=[0,0,0],recovered=[7,7,4,4]))
        row = self.rows[SLOTS[1]]['recovered']['measures']
        self.assertEqual([x['hit'][0] for x in row['relative']],[False,False,True,True])
        self.assertTrue(all(p[-1]['hit'][0] and all(p[-1]['hit'][1:]) for p in row.values()))
        for p in self.rows[SLOTS[3]]['recovered']['measures'].values():
            self.assertEqual([x['hit'][0] for x in p],[True,True,False,False])


if __name__=='__main__':
    unittest.main()
