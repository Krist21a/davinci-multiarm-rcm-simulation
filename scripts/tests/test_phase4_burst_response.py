"""Verify paired timing counterfactuals from repository receipts only."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]

import phase4_burst_response as study
from phase4_burst_response import ROOT,HOME,read,sha

P = HOME/study.ID
PIN = '51f3882ec490f0369e672654ec7d7af0c1464b4c89e5bd0ae1797910008dab5e'


class BurstResponseTests(unittest.TestCase):
    def test_replay_seals(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        self.assertEqual(sha(HOME/study.old.ID/'summary.json'),cfg['reference'])
        self.assertEqual(cfg['timing'],sha(study.fresh.SPEC))
        for k,v in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        x = read(P/'scores.json')
        h = sha256((json.dumps(x['plans'],indent=2,allow_nan=False)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))
        archive = read(HOME/study.old.ID/'scores.json')
        r = study.summarize(x['rows'],x['plans'],archive)
        self.assertEqual(read(P/'summary.json'),dict(r,lock=sha(P/'lock.json'),scores=sha(P/'scores.json')))
        self.assertEqual((r['won'],r['lost'],r['tied']),(3,0,17))
        self.assertEqual([c['exact'] for c in r['results'].values()],[17,20])
        bad = deepcopy(x['rows'])
        bad['probe_1_0']['nominal']['stationary_shutter']['travel_mm'][0] += .01
        with self.assertRaises(ValueError):
            study.summarize(bad,x['plans'],archive)

    def test_only_one_extra_stationary_tick(self):
        plan = read(P/'scores.json')['plans']['probe_0_0']
        t = np.arange(354,588)
        with self.assertRaises(ValueError):
            study.shift(t,plan)
        t[482-354:] = 482
        shifted = study.shift(t,plan)
        self.assertEqual(len(shifted),234)
        self.assertEqual(shifted[:86].tolist(),list(range(354,440)))
        self.assertEqual(shifted[86:].tolist(),t[85:-1].tolist())
        self.assertEqual(shifted[-1],t[-1])
