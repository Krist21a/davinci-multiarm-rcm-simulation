"""No real-time gate, scene data or third-stroke authority required for these checks."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_equal_tail_audit as study
from phase4_equal_tail_audit import ROOT,HOME,read,sha,allocate,old

P = HOME/study.ID
PIN = 'ccfb7a53e82fc8db9dd72b62776d924cc3a42909966535ba4be2f9b8bc8b5846'


class EqualTailTests(unittest.TestCase):
    def test_same_travel_and_timing(self):
        live = read(HOME/old.fresh.ID/'audit/scores.json')
        for n,x in read(P/'scores.json')['plans'].items():
            p = x['plan']
            self.assertEqual(p,live[n]['observation']['allocation']['estimate'])
            a,b = allocate.prior(p),allocate.steps(p)
            self.assertEqual(a[:12],b[:12])
            self.assertEqual([t for t,v in a],[t for t,v in b])
            mm = np.array([v for t,v in b])*1000.
            np.testing.assert_allclose(mm.sum(axis=0),p['moves']['independent'],rtol=0.,atol=1.e-12)
            np.testing.assert_allclose(mm[24:].sum(axis=0),[.30,.30],rtol=0.,atol=1.e-12)
            self.assertTrue((mm>0.).all() and (mm<=.05).all() and (mm[12:24].sum(0)<=.6+1.e-12).all())
            bad = deepcopy(p)
            bad['moves']['independent'][1] += .1
            with self.assertRaises(ValueError):
                allocate.steps(bad)

    def test_recompute_comparison(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        self.assertEqual(sha(HOME/old.ID/'summary.json'),cfg['source'])
        self.assertEqual(sha(HOME/old.fresh.ID/'audit/summary.json'),cfg['live'])
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        data = read(P/'scores.json')
        h = sha256((json.dumps(data['plans'],indent=2,allow_nan=False)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))
        reference = read(HOME/old.ID/'scores.json')
        s = study.summarize(data['plans'],data['rows'],reference)
        self.assertEqual(read(P/'summary.json'),dict(s,lock=sha(P/'lock.json'),scores=sha(P/'scores.json')))
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        self.assertEqual(s['results']['prior']['joint'],17)
        data['rows']['probe_1_0']['nominal']['equal_tail']['travel_mm'][0] += .01
        with self.assertRaises(ValueError):
            study.summarize(data['plans'],data['rows'],reference)

    def test_earlier_simulation_on_reached_frames(self):
        ctrl = read(HOME/old.ID/'scores.json')['rows']
        live = read(HOME/old.fresh.ID/'audit/scores.json')
        delta = []
        for n,x in live.items():
            replay = ctrl[n]['nominal']['stationary_shutter']['extra_frames']
            for t in ('440','465'):
                if t in x['spans']:
                    delta.extend(abs(v['mm']-replay[t][a]['mm']) for a,v in x['spans'][t].items())
        self.assertEqual(len(delta),21)
        self.assertLess(max(delta),.000022)
