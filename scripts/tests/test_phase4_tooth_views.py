"""Verify unmarked two-bite study receipts without a simulator or the raw frame archive."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]

import phase4_tooth_views_audit as audit
from phase4_tooth_views_audit import trial,prior,physics,study,sha,read,HOME,ROOT,SLOTS

BASE = HOME/trial.ID
REPORT = BASE/'audit'
PIN = '21978dd40153bd8480cdb5ccde9c325eab3350468db1e1a5e9e0f28487db7d2d'


def digest(obj):
    return sha256((json.dumps(obj,allow_nan=False,indent=2)+'\n').encode()).hexdigest()


class ToothViewsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = read(BASE/'registration.json')
        cls.cfg = read(REPORT/'start.json')
        cls.rows = read(REPORT/'scores.json')
        cls.summary = read(REPORT/'summary.json')
        cls.old = read(HOME/prior.ID/'registration.json')
        cls.plans = read(HOME/study.ID/'scores.json')['plans']

    def test_provenance(self):
        self.assertEqual(sha(REPORT/'summary.json'),PIN)
        self.assertEqual(sha(trial.SPEC),trial.PIN)
        self.assertEqual(self.cfg['spec'],trial.PIN)
        self.assertEqual(sha(BASE/'lock.json'),self.cfg['physical'])
        self.assertEqual(sha(HOME/prior.ID/'lock.json'),read(trial.SPEC)['physical'])
        self.assertEqual(sha(HOME/study.ID/'summary.json'),self.cfg['response'])
        for name in ('registration.json','outcomes.json'):
            self.assertEqual(sha(BASE/name),read(BASE/'lock.json')[name])
        previous = self.old['acquisition_sources']
        files = self.batch['acquisition_sources']
        self.assertTrue(previous.items()<=files.items())
        for f,h in {**{k:v for k,v in files.items() if k not in previous},**self.cfg['inputs']}.items():
            self.assertEqual(sha(ROOT/f),h,f)
        self.assertEqual(read(REPORT/'lock.json'),dict(start=sha(REPORT/'start.json'),
            predictions=digest({n:r['observation'] for n,r in self.rows.items()})))
        self.assertFalse(self.summary['authority'] or self.summary['qualification'] or self.summary['independent_trials'])

    def test_matched_prescription(self):
        ref = self.old['binding']['reacquire']
        new = trial.bind(ref,self.plans)
        self.assertEqual(new,self.batch['binding']['reacquire'])
        for n in SLOTS:
            self.assertEqual(new[n]['images'],self.rows[n]['observation']['paired'][:7])
            self.assertEqual(new[n]['plan']['mm'][1],ref[n]['plan']['mm'][1])
            path = trial.task.steps(new[n]['plan'])
            self.assertEqual([i for i,_ in path],[*range(415,463,2),*range(464,482,2)])
        broken = deepcopy(self.plans)
        broken['probe_0_0']['native']['mm'][1] += .01
        with self.assertRaises(ValueError):
            trial.bind(ref,broken)

    def test_independent_scoring(self):
        old = read(HOME/prior.ID/'audit/scores.json')
        result = physics.summarize(self.rows,self.cfg)
        self.assertEqual(self.summary,dict(result,comparison=audit.paired(self.rows,old,self.plans),
                         lock=sha(REPORT/'lock.json'),scores=sha(REPORT/'scores.json'),
                         scorer=sha(Path(audit.__file__))))
        self.assertEqual((result['attempts'],result['verified'],result['steps'],result['cuts']),(4,4,2064,8))
        self.assertEqual((result['three_spans'],result['false_normal'],result['false_veto']),(24,0,9))
        bad = deepcopy(self.rows)
        bad['probe_0_0']['observation']['paired'][0] = 'unmatched'
        with self.assertRaises(ValueError):
            audit.paired(bad,old,self.plans)
