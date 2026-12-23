"""A shorter positive third allowance cannot authorize a fourth movement."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_partial_burst_audit as study
from phase4_partial_burst_audit import HOME,ROOT,portion,read,sha

P = HOME/study.ID
V = HOME/study.live.ID/'audit'
PIN = '55c2361c7edea5fc675bde7fad666d9bdcbd833adccfdfda3dc997524786daea'


def example():
    x = read(V/'scores.json')['probe_0_0']['observation']
    gates = x['gates']
    return (x['allocation']['estimate'],[g['decision']['verdict'] for g in gates[:2]],
            gates[2]['view'],gates[2]['decision']['verdict'])


class PartialTests(unittest.TestCase):
    def test_positive_only(self):
        plan,old,view,v = example()
        x = portion.offer(plan,old,view,v)
        self.assertFalse(x['authority'])
        self.assertEqual(len(x['steps_m']),6)
        self.assertLessEqual(max(x['steps_m']),.00005)
        self.assertAlmostEqual(sum(x['steps_m']),v['requested_m'])
        self.assertAlmostEqual(sum(x['steps_m'])+x['unspent_m'],.0003)
        self.assertIsNone(portion.offer(plan,old,view,None))
        self.assertIsNone(portion.offer(plan,old,view,dict(v,action='in_band')))
        for d in (dict(v,requested_m=.0003),dict(v,digest=old[0]['digest']),
                  dict(v,micro_m=v['micro_m'][:1]),dict(v,e_out_mm=.119)):
            with self.assertRaises(ValueError):
                portion.offer(plan,old,view,d)
        view['uncertainty']['labels']['combined'] = 'unresolved'
        self.assertIsNone(portion.offer(plan,old,view,v))

    def test_untouched_start_and_stationary_finish(self):
        w = SimpleNamespace(tcp=np.zeros((465,2,3,4)),u=np.array([1.,0.,0.]))
        offer = portion.offer(*example())
        for k,delta in study.MODES.items():
            a = study.trajectory(w,offer,k)
            self.assertEqual(len(a),126)
            self.assertTrue(np.array_equal(a[:112],w.tcp[353:]))
            self.assertTrue(np.array_equal(a[-3],a[-1]))
            expected = (offer['requested_m'] if k!='hold' else 0.)+np.array(delta)*1.e-6
            np.testing.assert_allclose(a[-1,:,0,3]*[-1,1],expected,rtol=0.,atol=1.e-15)
            self.assertTrue(np.array_equal(a[112::2],a[113::2]))

    def test_recompute_all(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        self.assertEqual(cfg['spec'],sha(study.live.SPEC))
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        evidence = read(V/'scores.json')
        data = read(P/'scores.json')
        proposals = study.proposals({n:r['observation'] for n,r in evidence.items()})
        self.assertEqual(data['selected'],proposals)
        raw = dict(witness=sha(V/'lock.json'),selected=proposals)
        self.assertEqual(data['witness'],raw['witness'])
        h = sha256((json.dumps(raw,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))
        s = study.summarize(proposals,data['rows'],evidence)
        self.assertEqual(dict(s,lock=sha(P/'lock.json'),scores=sha(P/'scores.json'),
                              verification=sha(V/'summary.json')),read(P/'summary.json'))
        self.assertFalse(s['qualification'] or s['independent_trials'] or s['authority'])
        bad = deepcopy(data['rows'])
        bad['probe_0_0']['nominal']['prefix_error_mm'] = .001
        with self.assertRaises(ValueError):
            study.summarize(proposals,bad,evidence)
