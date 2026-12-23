"""Check the archived research receipts without raw images or motion."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_tooth_response as audit

PIN = 'bd0c5f10c7fc38b4d5cb83624c9e39f9eb6f02d0bd279c77cda3ebc27e7dbed9'
BASE = audit.HOME/audit.ID


def digest(obj):
    return sha256((json.dumps(obj,allow_nan=False,indent=2)+'\n').encode()).hexdigest()


class ReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = audit.read(BASE/'start.json')
        cls.data = audit.read(BASE/'scores.json')
        cls.summary = audit.read(BASE/'summary.json')
        cls.lock = audit.read(BASE/'lock.json')

    def test_chain(self):
        self.assertEqual(audit.sha(BASE/'summary.json'),PIN)
        self.assertEqual(self.summary['scores'],audit.sha(BASE/'scores.json'))
        self.assertEqual(self.summary['lock'],audit.sha(BASE/'lock.json'))
        self.assertEqual(self.lock['start'],audit.sha(BASE/'start.json'))
        for f,s in self.cfg['inputs'].items():
            self.assertEqual(audit.sha(audit.ROOT/f),s,f)
        for obj in (self.cfg,self.summary):
            self.assertFalse(obj['authority'] or obj['qualification'] or obj['independent_trials'])

    def test_bound_optical_prescription(self):
        plans = self.data['plans']
        self.assertEqual(self.lock['predictions'],digest(plans))
        optics = audit.read(audit.HOME/audit.vision.ID/'scores.json')
        self.assertEqual(audit.sha(audit.HOME/audit.vision.ID/'summary.json'),self.cfg['vision'])
        for n,p in plans.items():
            self.assertEqual(p['native'],optics['plans'][n]['proposal'])
            self.assertEqual(p['wide']['mm'][1],p['native']['mm'][1])
            for v in p.values():
                for err in audit.parent.ERR:
                    seq = audit.parent.sequence(v,audit.METHOD,err)
                    self.assertEqual(len(seq),33)
                    self.assertTrue(all(0.<d<=.05+1.e-14 for _,*pair in seq for d in pair))

    def test_all_paired_outcomes(self):
        archive = audit.read(audit.HOME/audit.parent.ID/'scores.json')
        info = audit.summarize(self.data['rows'],self.data['plans'],archive)
        self.assertEqual(info,{k:self.summary[k] for k in info})
        for m in audit.MODES:
            self.assertEqual(info['results'][m]['available'],20)
        rows = deepcopy(self.data['rows'])
        rows['probe_0_0']['native']['nominal']['exact'] = False
        with self.assertRaises(ValueError):
            audit.summarize(rows,self.data['plans'],archive)

    def test_no_interpolation_after_refusal(self):
        rows,plans = deepcopy((self.data['rows'],self.data['plans']))
        n = 'probe_1_0'
        plans[n]['native'] = None
        archive = audit.read(audit.HOME/audit.parent.ID/'scores.json')
        with self.assertRaises(ValueError):
            audit.summarize(rows,plans,archive)
        rows[n]['native'] = {}
        self.assertEqual(audit.summarize(rows,plans,archive)['results']['native']['available'],15)
