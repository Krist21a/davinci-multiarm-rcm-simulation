"""Offline verification from small receipts. No simulator, external archive or motion permission."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_entrance_visibility_score as grader
from phase4_entrance_visibility_audit import ROOT,HOME,SLOTS,read,sha,ID,previous,STAGES,CONTROL

BASE = HOME/ID
PIN = '649a43d3b7946e0e339dabc1daa6b69de1e7e5df5ee0526310970e2d3f4a0c6b'


class EntranceVisibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = read(BASE/'start.json')
        cls.rows = read(BASE/'scores.json')
        cls.summary = read(BASE/'summary.json')

    def test_optical_archive_and_prior_stops(self):
        self.assertEqual(sha(BASE/'summary.json'),PIN)
        self.assertEqual(self.cfg['archive'],sha(HOME/previous.ID/'summary.json'))
        for f,h in self.cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        for g,cohort in self.rows.items():
            files = read(HOME/g/'lock.json')
            for n,r in cohort.items():
                self.assertEqual(r is not None,n+'/third_arrival.npz' in files)
                if r is not None:
                    for item in r['observations']['rows'].values():
                        self.assertIn(n+'/'+item['tag']+'.npz',files)
        data = {g:{n:r['observations'] if r else None for n,r in v.items()} for g,v in self.rows.items()}
        payload = json.dumps(data,allow_nan=False,indent=2)+'\n'
        self.assertEqual(read(BASE/'lock.json'),dict(start=sha(BASE/'start.json'),
                         predictions=sha256(payload.encode()).hexdigest()))
        self.assertEqual(self.summary,dict(grader.summarize(self.rows,self.cfg),scorer=sha(Path(grader.__file__)),
                         scores=sha(BASE/'scores.json'),lock=sha(BASE/'lock.json')))
        self.assertFalse(self.summary['authority'] or self.summary['qualification'] or self.summary['independent_trials'])

    def test_occlusion_suppresses_predictions(self):
        self.assertEqual([self.summary[k] for k in ('closures','origins','earlier_stops')],[10,6,6])
        s = self.summary['groups']
        self.assertEqual([s['transfer']['stages'][k]['both'] for k in STAGES[:2]],[2,3])
        for group in s.values():
            for k in STAGES[2:]:
                self.assertEqual(group['stages'][k]['both'],0)
            self.assertEqual(group['stages']['arrival']['visible_ends'],0)
            self.assertIsNone(group['stages']['arrival']['mean_mm'])
        prior = read(HOME/previous.ID/'scores.json')
        for g in CONTROL:
            for n,v in self.rows[g].items():
                if v:
                    early = [v['observations']['rows'][key]['visual'] for key in STAGES[:2]]
                    self.assertEqual(early,prior[n]['observation']['control']['images'])

    def test_rejects_substitution_of_old_chart_or_frame(self):
        for bad in ('reference','digest','jaw','missing','clock'):
            z = deepcopy(self.rows)
            samples = z[CONTROL[0]][SLOTS[0]]['observations']['rows']
            x = samples['arrival']['visual']
            if bad=='clock':
                samples['arrival']['step'] -= 1
            elif bad=='jaw':
                x['jaw'] = 'closed'
            elif bad=='missing':
                del x['missing']['left']
            else:
                x[bad] = samples['park_a']['visual']['digest']
            with self.assertRaises(ValueError):
                grader.summarize(z,self.cfg)


if __name__=='__main__':
    unittest.main()
