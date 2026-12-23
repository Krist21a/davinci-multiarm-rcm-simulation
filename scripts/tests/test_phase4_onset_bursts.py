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
import phase4_metered_bursts_audit as audit
from phase4_onset_bursts_audit import trial,sequence
from run_phase4_optical_bursts_v5 import task
from phase4_optical_bursts_audit import ROOT,HOME,sha,read,SLOTS

BASE = HOME/trial.ID
P = BASE/'audit'
PREV = HOME/trial.previous.ID
PIN = '90e3c24a8266e0232a60c3d1455f0e309668481ad262ddb264fc2926c9fbddb9'


@patch.object(audit,'sequence',sequence)
class OnsetBurstTests(unittest.TestCase):
    def test_binding(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        spec = read(trial.SPEC)
        self.assertEqual(cfg['controls'],spec)
        self.assertEqual(spec['paired'],sha(PREV/'audit/summary.json'))
        self.assertEqual(spec['replay'],sha(HOME/'phase4_right_onset_v1/summary.json'))
        self.assertEqual(spec['selected'],'uniform')
        self.assertEqual(spec['partial'],sha(HOME/'phase4_partial_burst_v1/summary.json'))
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

    def test_matched_controls_and_exposure_order(self):
        rows = read(P/'scores.json')
        ctrl = read(PREV/'audit/scores.json')
        self.assertEqual(list(rows),list(SLOTS))
        for n,r in rows.items():
            self.assertTrue(r['verified'] and r['matched'] and r['paired'])
            a,b = r['observation'],ctrl[n]['observation']
            self.assertEqual(r['previous_steps'],ctrl[n]['steps'])
            self.assertEqual(r['comparison_steps'],415)
            self.assertFalse(r['previous_full_match'])
            self.assertEqual(a['images'][:7],b['images'][:7])
            self.assertEqual(a['allocation'],b['allocation'])
            self.assertEqual(a['first'],b['first'])
            self.assertEqual([x['decision'] for x in a['gates'][:1]],[x['decision'] for x in b['gates'][:1]])
            split = audit.abbreviated(a['gates'])
            ticks,epochs,begin = audit.timing(split)
            self.assertEqual(ticks,list(task.SPLIT_TICKS if split else task.TICKS))
            self.assertEqual(epochs,list(task.SPLIT_EPOCHS if split else task.EPOCHS))
            self.assertEqual(begin,list(task.SPLIT_BEGIN if split else task.BEGIN))
            path = audit.expected(a['allocation']['estimate'],a['gates'])
            self.assertEqual(len(path),r['commands']['pairs'])
            self.assertEqual([int(x) for x in r['spans']],ticks[:len(a['observations'])])
            np.testing.assert_allclose(np.array(path)[:,1:].sum(0),r['commands']['travel_mm'],rtol=0.,atol=1.e-12)
            for key in ('first_right','total_right'):
                self.assertLess(r[key]['peak_mm'],.15)
                self.assertGreaterEqual(r[key]['losses'],0)
            self.assertEqual(r['first_right']['end'],440)
            self.assertEqual(r['total_right']['end'],r['steps'])
            p = a['allocation']['estimate']
            computed = trial.motion.steps(p,read(trial.SPEC)['selected'])
            expected = sequence(p,'independent','nominal')
            np.testing.assert_allclose([(t,l*1000.,z*1000.) for t,(l,z) in computed],expected,rtol=0.,atol=1.e-12)
            self.assertAlmostEqual(sum(x[2] for x in path[:12]),p['mm'][1]/3.)
            for i,g in enumerate(a['gates']):
                d = g['decision']
                self.assertEqual(g['view']['images'],a['images'][:3]+a['images'][5+i*2:7+i*2])
                if d['allowed']:
                    self.assertTrue(task.dual.match(d['verdict'],g['view']))
                else:
                    self.assertEqual(i,len(a['gates'])-1)

    def test_summary_and_no_credit_after_refusal(self):
        rows = read(P/'scores.json')
        s = audit.summarize(rows)
        self.assertEqual(read(P/'summary.json'),dict(s,lock=sha(P/'lock.json'),scores=sha(P/'scores.json'),
            scorer=sha(Path(receipts.__file__))))
        self.assertEqual((s['attempts'],s['verified'],s['paired'],s['cuts']),(4,4,4,8))
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        for field in ('end','pairs','budget'):
            bad = deepcopy(rows)
            slot = bad['probe_0_0']
            if field=='end':
                slot['observation']['end'] = 'invalid_credit'
            elif field=='pairs':
                slot['commands']['pairs'] += 3
            else:
                slot['observation']['gates'][0]['decision']['verdict']['requested_m'] += .000001
            with self.assertRaises(ValueError):
                audit.summarize(bad)
