"""Verify unmarked two-bite study receipts without a simulator or the raw frame archive."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]

import phase4_tooth_entrance as audit
from phase4_tooth_entrance import HOME,trial,prior,read,sha,SLOTS

PIN = 'fb671512e16e090a181f5c084c07e6ed53866ce0930ce63d97516c486165049f'
BASE = HOME/audit.ID


def digest(obj):
    return sha256((json.dumps(obj,allow_nan=False,indent=2)+'\n').encode()).hexdigest()


class ToothEntranceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = read(BASE/'start.json')
        cls.data = read(BASE/'scores.json')
        cls.summary = read(BASE/'summary.json')
        cls.lock = read(BASE/'lock.json')

    def test_chain(self):
        self.assertEqual(sha(BASE/'summary.json'),PIN)
        self.assertEqual(self.summary['scores'],sha(BASE/'scores.json'))
        self.assertEqual(self.summary['lock'],sha(BASE/'lock.json'))
        self.assertEqual(self.lock['start'],sha(BASE/'start.json'))
        for f,s in self.cfg['inputs'].items():
            self.assertEqual(sha(audit.ROOT/f),s,f)
        for obj in (self.cfg,self.summary):
            self.assertFalse(obj['authority'] or obj['qualification'] or obj['independent_trials'])

    def test_sealed_prediction(self):
        self.assertEqual(self.lock['predictions'],digest(self.data['forecast']))
        self.assertEqual(self.cfg['baseline'],sha(HOME/prior.ID/'summary.json'))
        p = HOME/trial.ID/'audit'
        self.assertEqual(self.data['forecast']['optical'],sha(p/'lock.json'))
        self.assertEqual(self.summary['witness'],sha(p/'summary.json'))
        pred = self.data['forecast']['rows']
        images = read(p/'scores.json')
        station = read(HOME/trial.ID/'registration.json')['station']
        model,limits = audit.source.run.first.reach.constants()[:2]
        for n in SLOTS:
            view = images[n]['observation']['observed'][-1]
            x = pred[n]['visible']
            self.assertEqual(x['ticks'],[515,516])
            self.assertEqual(audit.planner.propose(view,x['images'],station,model,limits),pred[n]['proposal'])

    def test_transfer_and_denials(self):
        pred = self.data['forecast']['rows']
        images = read(HOME/trial.ID/'audit/scores.json')
        baseline = read(HOME/prior.ID/'scores.json')
        r = audit.summarize(self.data['rows'],pred,images,baseline)
        self.assertEqual(r,{k:self.summary[k] for k in r})
        for m,item in r['results'].items():
            self.assertEqual(item['tested']+item['refused'],4)
            self.assertLessEqual(item['with_all'],item['with_late'])
            self.assertLessEqual(item['with_late'],item['joint'])
        bad = deepcopy(pred)
        bad['probe_0_0']['visible']['ticks'] = [483,484]
        with self.assertRaises(ValueError):
            audit.poses(bad,images)
        bad = deepcopy(pred)
        bad['probe_0_0']['normal'][0] = not bad['probe_0_0']['normal'][0]
        with self.assertRaises(ValueError):
            audit.poses(bad,images)
