"""Offline verification from small receipts. No simulator, external archive or motion permission."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_entrance_balance_score as audit
from phase4_entrance_balance_audit import ID,entrance,trial,read,sha,HOME,KEYS,METHODS,optical,SLOTS
from phase4_slit_entrance_audit import ROOT,cut

BASE = HOME/ID
PIN = '004ddf646895ed5b0d6a70d33dddf1eae90e6827ef3427b80f09af1a5c290adc'


class EntranceBalanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = read(BASE/'start.json')
        cls.rows = read(BASE/'scores.json')
        cls.summary = read(BASE/'summary.json')

    def test_seals_and_complete_gradings(self):
        self.assertEqual(sha(BASE/'summary.json'),PIN)
        self.assertEqual(self.cfg['optical'],sha(HOME/entrance.ID/'lock.json'))
        self.assertEqual(self.cfg['geometry'],sha(HOME/trial.ID/'audit/lock.json'))
        for f,h in self.cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        data = json.dumps({n:r['input'] for n,r in self.rows.items()},allow_nan=False,indent=2)+'\n'
        self.assertEqual(read(BASE/'lock.json'),dict(start=sha(BASE/'start.json'),
                         predictions=sha256(data.encode()).hexdigest()))
        self.assertEqual(self.summary,dict(audit.summarize(self.rows,self.cfg),scorer=sha(Path(audit.__file__)),
                         scores=sha(BASE/'scores.json'),lock=sha(BASE/'lock.json')))
        self.assertFalse(self.summary['authority'] or self.summary['qualification'] or self.summary['independent_trials'])

    def test_archived_optics_reproduce_all_proposals(self):
        def observations(p):
            return {n:x['observation'] for n,x in read(p/'scores.json').items()}
        station = read(HOME/trial.ID/'registration.json')['station']
        inputs = observations(HOME/trial.ID/'audit')
        views = observations(HOME/entrance.ID)
        self.assertEqual(optical(inputs,views,station),{n:r['input'] for n,r in self.rows.items()})
        views[SLOTS[0]]['early']['images'] = views[SLOTS[0]]['late']['images']
        with self.assertRaises(ValueError):
            optical(inputs,views,station)

    def test_matched_baseline_and_incomplete_cases(self):
        old = read(HOME/cut.ID/'scores.json')
        for n,row in self.rows.items():
            self.assertEqual(row['origin'],old[n]['origin'])
            for k,previous in (('control','control'),('early','recovered')):
                self.assertEqual(row['profiles'][k]['absolute'],old[n]['profiles'][previous]['absolute'])
            for k in KEYS:
                plan = row['input'][k]
                if 'minimum' in plan['plans']:
                    z = plan['plans']['minimum']
                    self.assertGreaterEqual(min(z['gaps_mm']),plan['pixel_mm'])
                    self.assertLessEqual(z['max_start_mm'],.4)
                    self.assertFalse(z['authority'])
                else:
                    self.assertEqual(set(plan['denied']),set(METHODS))
                    self.assertEqual(n,SLOTS[2])
        self.assertEqual((self.summary['profiles'],self.summary['origins']),(30,3))
        s = self.summary['results']
        self.assertEqual([s['control'][m]['joint'] for m in METHODS],[4,4,1])
        self.assertEqual([s['late'][m]['exact'] for m in METHODS],[2,3,0])
        self.assertEqual([s['late'][m]['joint'] for m in METHODS],[1,2,0])
        self.assertEqual(s['early']['minimum']['extra'],1)
        self.assertTrue(all(s[k][m]['joint_local']==0 for k in ('early','late') for m in METHODS))

    def test_no_waiver_of_contacts_kinematics_or_refusal(self):
        for kind in ('kinematics','entry','authority','contact','denial'):
            rows = deepcopy(self.rows)
            p = rows[SLOTS[1]]['input']['late']['plans']['minimum']
            if kind=='kinematics':
                p['travel_mm'] = 2.01
            elif kind=='entry':
                p['gaps_mm'][0] = 0.
            elif kind=='authority':
                p['authority'] = True
            elif kind=='contact':
                rows[SLOTS[1]]['profiles']['late']['minimum']['raw']['min_kept'] = 1
            else:
                del rows[SLOTS[2]]['input']['early']['denied']['absolute']
            with self.assertRaises(ValueError):
                audit.summarize(rows,self.cfg)


if __name__=='__main__':
    unittest.main()
