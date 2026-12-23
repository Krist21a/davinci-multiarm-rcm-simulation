"""Regression checks for the history veto, paired motion and sealed counterexamples."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_excursion_grid_audit as study
from phase4_excursion_grid_audit import HOME,ROOT,profile,read,sha,eye

P = HOME/study.ID
PIN = '28cd02666a32fc42c125720d7b976f56390afad0ed45825579bfdfdd57d8d108'


class ExcursionTests(unittest.TestCase):
    def test_joint_history(self):
        def pair(x,y):
            return [x]*2,[y]*4
        end = pair(.11,.22)
        origin = pair(.50,.60)
        examples = [[end],[pair(.5,.2),pair(.2,.6),end],
                    [origin,(None,None),end],[pair(-.25,.25),origin,end]]
        for items in examples:
            r = eye.classify(items)
            self.assertEqual(r['votes']['both'],eye.PULL)
            self.assertEqual(r['votes']['returning'],eye.UNKNOWN)
            self.assertFalse(r['authority'])
        self.assertTrue(eye.classify(examples[-1])['outside'])
        self.assertEqual(eye.classify([origin,end])['votes']['returning'],eye.PULL)
        self.assertEqual(eye.forecast([origin,pair(.31,.42)],(200,200))['votes']['returning'],eye.PULL)
        self.assertEqual(eye.classify([pair(.0,-.30),pair(.0,.10)])['votes']['outward'],eye.UNKNOWN)
        with self.assertRaises(ValueError):
            eye.forecast([origin],[300,301])

    def test_no_future_positions_and_static_pair(self):
        class World:
            tcp = np.zeros((484,2,3,4))
            u = np.asarray([0.,1.,0.])
        World.tcp[465:] = np.nan
        a = study.path(World,[300,200],None)
        self.assertEqual(len(a),485-353)
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_array_equal(a[:465-353],World.tcp[353:465])
        np.testing.assert_allclose(a[-1,:,1,3],[-.0003,.0002],rtol=0.,atol=1.e-16)
        np.testing.assert_array_equal(a[-3],a[-1])
        self.assertLessEqual(abs(np.diff(a[:,:,:,3],axis=0)).max(),.00005)

    def test_forecast_lock_and_complete_grid(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        for name,h in cfg['parents'].items():
            self.assertEqual(sha(HOME/name/'summary.json'),h)
        raw = read(P/'scores.json')
        tables = raw.pop('tables')
        h = sha256((json.dumps(raw,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))
        opt = read(HOME/profile.ID/'scores.json')
        observed = read(HOME/study.trial.ID/'audit/scores.json')
        result = study.summarize(raw,opt,tables,observed)
        self.assertEqual(dict(result,lock=sha(P/'lock.json'),scores=sha(P/'scores.json')),read(P/'summary.json'))
        self.assertEqual(result['results']['grid']['n'],75)
        self.assertFalse(result['authority'] or result['qualification'] or result['independent_trials'])
        wrong = deepcopy(tables)
        wrong['probe_0_0'].pop()
        with self.assertRaises(ValueError):
            study.summarize(raw,opt,wrong,observed)
