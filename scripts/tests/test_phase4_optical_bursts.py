"""Check sealed image decisions, including stopped runs, without loading raw simulator files."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]

import phase4_optical_bursts_audit as audit
import phase4_burst_receipts as receipts
import run_phase4_optical_bursts_v2 as fresh
from phase4_optical_bursts_audit import ROOT,HOME,sha,read,SLOTS


def digest(obj):
    return sha256((json.dumps(obj,allow_nan=False,indent=2)+'\n').encode()).hexdigest()


CASES = [(audit.trial,'b4f343e1449f4769b2f404c0ef0505140e3776276e12c0f45dc97cc937411673'),
         (fresh,'9e1a8d7329419bd0f647de7d0c675303276b7c2d7e89c0c0af94236dae789a03')]


class BurstEvidenceTests(unittest.TestCase):
    def test_optical_and_collection_seals(self):
        for trial,pin in CASES:
            base = HOME/trial.ID
            p = base/'audit'
            self.assertEqual(sha(p/'summary.json'),pin)
            batch = read(base/'registration.json')
            cfg = read(p/'start.json')
            self.assertEqual(cfg['controls'],read(trial.SPEC))
            self.assertEqual(sha(trial.SPEC),cfg['spec'])
            self.assertEqual(cfg['spec'],trial.PIN)
            self.assertEqual(cfg['physical'],sha(base/'lock.json'))
            for f in ('registration.json','outcomes.json'):
                self.assertEqual(sha(base/f),read(base/'lock.json')[f])
            inherited = read(HOME/audit.trial.parent.ID/'registration.json')['acquisition_sources']
            files = batch['acquisition_sources']
            self.assertTrue(inherited.items()<=files.items())
            self.assertNotIn('reacquire',batch['binding'])
            self.assertEqual(batch['stage'],trial.ID)
            for f,h in {**{k:v for k,v in files.items() if k not in inherited},**cfg['inputs']}.items():
                self.assertEqual(sha(ROOT/f),h,f)
            rows = read(p/'scores.json')
            self.assertEqual(read(p/'lock.json'),dict(start=sha(p/'start.json'),
                predictions=digest({n:r['observation'] for n,r in rows.items()})))
            self.assertEqual(list(rows),list(SLOTS))
            self.assertFalse(cfg['qualification'] or cfg['authority'] or cfg['independent_trials'])

    def test_recompute_gates_and_movements(self):
        control = read(HOME/'phase4_tooth_request_v1/scores.json')['rows']
        _,radii = audit.task.channel.reader.calibration()
        for trial,_ in CASES:
            rows = read(HOME/trial.ID/'audit/scores.json')
            for n,r in rows.items():
                self.assertTrue(r['verified'] and r['matched'])
                a = r['observation']
                self.assertEqual(a['allocation'],control[n]['initial']['visual'])
                self.assertEqual(a['first'],control[n]['initial']['decision'])
                self.assertEqual(a['images'][:7],a['allocation']['images'])
                for i,g in enumerate(a['gates']):
                    v = g['view']
                    d = g['decision']
                    self.assertEqual(v['images'],a['images'][:3]+a['images'][5+i*2:7+i*2])
                    values = {k:v['measurements'][k]['mm'] for k in radii}
                    self.assertEqual(audit.task.dual.reader.interval.screen(values,radii),v['uncertainty'])
                    self.assertEqual(g['key'],'recovery_'+str(i+1))
                    if d['allowed']:
                        self.assertTrue(audit.task.dual.match(d['verdict'],v))
                    else:
                        self.assertEqual(i,len(a['gates'])-1)
                    if d['reason']=='pull':
                        self.assertIsNotNone(audit.task.segment(a['allocation']['estimate'],i,d['verdict']))
                path = trial.task.steps(a['allocation']['estimate'])
                k = r['commands']['pairs']
                self.assertEqual(k,trial.task.BEGIN[a['bursts']])
                self.assertLessEqual(max(r['commands']['travel_mm']),1.5+1.e-12)
                total = np.sum([p for t,p in path[:k]],axis=0)*1000.
                np.testing.assert_allclose(total,r['commands']['travel_mm'],rtol=0.,atol=1.e-12)

    def test_all_four_stops_or_confirmations_count(self):
        for trial,_ in CASES:
            p = HOME/trial.ID/'audit'
            rows = read(p/'scores.json')
            with patch.object(audit,'task',trial.task):
                s = audit.summarize(rows)
                self.assertEqual(read(p/'summary.json'),dict(s,lock=sha(p/'lock.json'),scores=sha(p/'scores.json'),
                    scorer=sha(Path(receipts.__file__))))
                self.assertEqual((s['attempts'],s['verified'],s['cuts']),(4,4,8))
                self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
                bad = deepcopy(rows)
                bad['probe_0_0']['commands']['pairs'] += 1
                with self.assertRaises(ValueError):
                    audit.summarize(bad)
                bad = deepcopy(rows)
                del bad['probe_3_0']
                with self.assertRaises(ValueError):
                    audit.summarize(bad)

    def test_receipt_adapter_preserves_float64(self):
        x = np.array([.0006,.00039638075681393853])
        pair = receipts.native(x)
        self.assertTrue(all(type(v) is float for v in pair))
        self.assertEqual(np.asarray(pair).tobytes(),x.tobytes())
        for bad in (x.astype('f'),x[:1],np.array([np.inf,0.]),x.reshape(2,1)):
            with self.assertRaises(ValueError):
                receipts.native(bad)

    def test_reproducible_first_stop(self):
        old,later = [read(HOME/t.ID/'audit/scores.json') for t,_ in CASES]
        for n,r in old.items():
            self.assertEqual(r['steps'],439)
            self.assertEqual(r['observation']['end'],'stale or moving snapshot')
            new = later[n]
            self.assertEqual(r['observation']['images'][:7],new['observation']['images'][:7])
            self.assertEqual(r['observation']['first'],new['observation']['first'])
            self.assertEqual(r['observation']['gates'][0]['decision'],new['observation']['gates'][0]['decision'])
            self.assertGreater(new['steps'],439)
