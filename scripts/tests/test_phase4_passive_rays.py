"""Verify exact finite-set order statistics and retain all terminal refusals."""
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_passive_rays_audit as audit
from phase4_passive_rays_audit import eye,read,sha,HOME,ROOT


class PassiveTests(unittest.TestCase):
    def test_extrema_agree_with_brute_force(self):
        rng = np.random.default_rng(9314)
        for n in (3,4):
            for _ in range(40):
                x = [rng.integers(-32,21,rng.integers(1,6))*.01 for _ in range(n)]
                q = np.array(list(product(*x)))
                med = np.median(q,axis=1)
                mad = np.median(abs(q-med[:,None]),axis=1)
                v = eye.envelope(x)
                self.assertAlmostEqual(med.min(),v['low'])
                self.assertAlmostEqual(med.max(),v['high'])
                self.assertAlmostEqual(mad.max(),v['max_mad'])

    def test_passive_is_not_active_or_terminal_authority(self):
        v = eye.envelope([[-.24],[-.22],[-.20]])
        self.assertTrue(v['passive'])
        self.assertFalse(v['normal'])
        for v in ([[-.12],[.20],[.21]],[[-.31],[0.],[.16]],[[0.,.2],[.21,-.1],[0.]]):
            self.assertFalse(eye.envelope(v)['passive'])
        for bad in ([],[[.1],[.1]],[[.1],[],[.1]],[[.01],[.02],[np.nan]]):
            with self.assertRaises(Exception):
                eye.envelope(bad)

    def test_all_five_measures_and_all_combinations(self):
        safe = [[[0.]*5 for _ in range(n)] for n in (3,5,7)]
        v = eye.bound(safe)
        self.assertEqual(v['combinations'],105)
        self.assertFalse(v['authority'])
        self.assertTrue(v['passive'] and v['normal'])
        for i in range(5):
            bad = deepcopy(safe)
            bad[0][-1][i] = bad[2][-1][i] = .13
            self.assertFalse(eye.bound(bad)['passive'])

    def test_all_registered_returns_and_interval_misses(self):
        p = HOME/audit.ID
        self.assertEqual(sha(p/'summary.json'),'ff2fd1bb7a5d0e8678e0833f8f20e7fdf4623c491939084dd1d98bf0e6f1f3fa')
        report = read(p/'summary.json')
        self.assertEqual(sha(p/'scores.json'),report['scores'])
        self.assertEqual(sha(p/'lock.json'),report['lock'])
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        plan = read(p/'start.json')
        for k,digest in plan['inputs'].items():
            self.assertEqual(sha(ROOT/k),digest)
        rows = read(p/'scores.json')
        self.assertEqual(plan['slots'],audit.schedule())
        result = audit.summarize(rows,plan['slots'])
        self.assertEqual(result,{k:report[k] for k in result})
        self.assertFalse(result['authority'] or result['qualification'] or result['independent_trials'])
        g = result['groups']
        self.assertEqual(sum(x['n'] for x in g.values()),117)
        self.assertEqual(sum(x['adverse'] for x in g.values()),0)
        self.assertEqual((g['previous']['passive'],g['previous']['covered']),(3,1))
        self.assertEqual((g['residual']['n'],g['residual']['passive']),(2,0))
        self.assertEqual([g['current'][k] for k in ('states','passive','disjoint','normal','covered')],[1,2,0,0,0])
        for key in ('shared','limit','counts','images'):
            bad = deepcopy(rows)
            q = bad[audit.trial.ID]['probe_2_0']['fourth_post']
            if key=='shared':
                q['shared'] = 0
            elif key=='limit':
                q['bounds']['limits']['recent']['max_mad'] = .17
            elif key=='counts':
                q['counts'][0] += 1
            else:
                q['images'][1] = q['images'][0]
            with self.assertRaises(Exception):
                audit.summarize(bad,plan['slots'])

    def test_motion_counterexample_does_not_replace_the_controller(self):
        import phase4_passive_challenge_audit as challenge
        p = HOME/challenge.ID
        report = read(p/'summary.json')
        self.assertEqual(sha(p/'summary.json'),'8877e9bf28669936888930409b4e2483158faa64d8f901039d770f8de616caaf')
        self.assertEqual(sha(p/'scores.json'),report['scores'])
        self.assertEqual(sha(p/'lock.json'),report['lock'])
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        plan = read(p/'start.json')
        for k,digest in plan['inputs'].items():
            self.assertEqual(sha(ROOT/k),digest)
        rows = read(p/'scores.json')
        s = challenge.summarize(rows,plan['slots'])
        self.assertEqual(s,{k:report[k] for k in s})
        self.assertEqual(sum(v['n'] for v in s['groups'].values()),113)
        self.assertEqual([s['groups']['pull'][k] for k in ('n','states','passive','full_misses')],[50,47,1,1])
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        g,n = audit.trial.ID,'probe_1_0'
        q = rows[g][n]['recovery_1']
        self.assertTrue(q['passive'] and q['disjoint_passive'])
        self.assertFalse(q['stationary'])
        self.assertGreater(q['loaded']['full']['mm'],1.7)
        self.assertLess(q['bounds']['limits']['loaded']['high'],.12)
        true_control = read(HOME/g/'dual/scores.json')[n]['rows'][1]
        self.assertEqual((q['tick'],q['images'][-1]),(true_control['tick'],true_control['images'][0]))
        self.assertEqual(true_control['transition'],'RECOVER_TENSION')
        self.assertEqual(true_control['requested_mm'],.6)
        self.assertTrue(true_control['correct'])
        missing = deepcopy(rows)
        del missing[g][n]['recovery_1']
        with self.assertRaises(Exception):
            challenge.summarize(missing,plan['slots'])


if __name__=='__main__':
    unittest.main()
