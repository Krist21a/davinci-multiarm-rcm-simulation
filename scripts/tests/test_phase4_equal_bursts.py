"""Confirm the unchanged paired prefix and independently sum permitted transactions."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]

import phase4_burst_receipts as receipts
from phase4_equal_bursts_audit import trial,audit,sequence,task,allocate
from phase4_optical_bursts_audit import ROOT,HOME,sha,read,SLOTS

BASE = HOME/trial.ID
P = BASE/'audit'
PREV = HOME/trial.previous.ID
PIN = '6be8c4e282b2e41ec0bbf093f0015ac82fa2e047fae8553d74d9ad5527e01f13'


class EqualBurstTests(unittest.TestCase):
    def test_binding(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        spec = read(trial.SPEC)
        self.assertEqual(cfg['controls'],spec)
        self.assertEqual(spec['paired'],sha(PREV/'audit/summary.json'))
        self.assertEqual(spec['replay'],sha(HOME/'phase4_equal_tail_v1/summary.json'))
        self.assertEqual(spec['previous_spec'],sha(trial.previous.SPEC))
        self.assertEqual(sha(trial.SPEC),trial.PIN)
        self.assertEqual(cfg['spec'],trial.PIN)
        self.assertEqual(cfg['physical'],sha(BASE/'lock.json'))
        for f in ('registration.json','outcomes.json'):
            self.assertEqual(sha(BASE/f),read(BASE/'lock.json')[f])
        batch = read(BASE/'registration.json')
        self.assertEqual(batch['stage'],trial.ID)
        self.assertNotIn('reacquire',batch['binding'])
        files = batch['acquisition_sources']
        old = read(PREV/'registration.json')['acquisition_sources']
        self.assertTrue(old.items()<=files.items())
        for f,h in {**{k:v for k,v in files.items() if k not in old},**cfg['inputs']}.items():
            self.assertEqual(sha(ROOT/f),h,f)
        rows = read(P/'scores.json')
        forecast = {n:r['observation'] for n,r in rows.items()}
        h = sha256((json.dumps(forecast,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))

    def test_independent_schedule_and_decisions(self):
        rows = read(P/'scores.json')
        ctrl = read(PREV/'audit/scores.json')
        self.assertEqual(list(rows),list(SLOTS))
        with task.fresh(),patch.object(task.original,'steps',allocate.steps):
            for n,r in rows.items():
                self.assertTrue(r['verified'] and r['matched'])
                a,b = r['observation'],ctrl[n]['observation']
                self.assertEqual(a['images'][:9],b['images'][:9])
                self.assertEqual(a['allocation'],b['allocation'])
                self.assertEqual(a['first'],b['first'])
                self.assertEqual([x['decision'] for x in a['gates'][:2]],[x['decision'] for x in b['gates'][:2]])
                plan = a['allocation']['estimate']
                expected = sequence(plan,'independent','nominal')
                path = allocate.steps(plan)
                self.assertEqual([t for t,x in path],[t for t,x,y in expected])
                np.testing.assert_allclose(np.array([x for _,x in path])*1000.,np.array(expected)[:,1:],
                                           rtol=0.,atol=1.e-14)
                moved = r['commands']['pairs']
                self.assertEqual(moved,task.BEGIN[a['bursts']])
                np.testing.assert_allclose(np.array(expected)[:moved,1:].sum(0),r['commands']['travel_mm'],
                                           rtol=0.,atol=1.e-12)
                for i,g in enumerate(a['gates']):
                    d = g['decision']
                    v = d['verdict']
                    self.assertEqual(g['view']['images'],a['images'][:3]+a['images'][5+i*2:7+i*2])
                    if d['allowed']:
                        self.assertTrue(task.dual.match(v,g['view']))
                    else:
                        self.assertEqual(i,len(a['gates'])-1)
                    if d['reason']=='pull':
                        self.assertIsNotNone(task.original.segment(plan,i,v))
                    if d['reason']=='exceeds_request':
                        self.assertTrue(task.dual.match(v,g['view']))
                        self.assertIsNone(task.original.segment(plan,i,v))
                        self.assertEqual(moved,task.BEGIN[i])

    def test_full_denominator_and_no_false_confirmation(self):
        rows = read(P/'scores.json')
        with patch.object(audit,'task',task):
            s = audit.summarize(rows)
            self.assertEqual(read(P/'summary.json'),dict(s,lock=sha(P/'lock.json'),scores=sha(P/'scores.json'),
                scorer=sha(Path(receipts.__file__))))
            self.assertEqual((s['attempts'],s['verified'],s['cuts']),(4,4,8))
            self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
            bad = deepcopy(rows)
            bad['probe_0_0']['observation']['end'] = 'confirmed'
            with self.assertRaises(ValueError):
                audit.summarize(bad)
            del bad['probe_0_0']
            with self.assertRaises(ValueError):
                audit.summarize(bad)
