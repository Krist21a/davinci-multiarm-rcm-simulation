"""Test the residual travel bound without requiring native simulation on other machines."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_balance_limit as study
from phase4_balance_limit import HOME,ROOT,old,read,sha

P = HOME/study.ID
PIN = '0ab2fe7e3958093718357186f4cecaf76f605a7770da5c8e0682c289e7f070c1'


class BalanceTests(unittest.TestCase):
    def test_matched_history_and_target(self):
        w = SimpleNamespace(tcp=np.zeros((465,2,3,4)),u=np.array([1.,0.,0.]))
        for v in read(P/'scores.json')['selected'].values():
            x = v['offer']
            if x is None:
                continue
            for a in study.ERR:
                hold = study.path(w,x,(a,'static'))
                self.assertTrue(np.array_equal(hold[:126],study.PREFIX(w,x,a)))
                for b,delta in study.ERR.items():
                    path = study.path(w,x,(a,b))
                    self.assertTrue(np.array_equal(path[:125],hold[:125]))
                    self.assertTrue(np.array_equal(path[-3],path[-1]))
                    self.assertEqual(path.shape,(133,2,3,4))
                    np.testing.assert_allclose(path[-1,:,0,3]*[-1.,1.],.0003+np.array(delta)*1.e-6,
                                               rtol=0.,atol=1.e-15)
            with self.assertRaises(ValueError):
                study.path(w,dict(x,unspent_m=.00025),('nominal','nominal'))

    def test_recompute(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        self.assertEqual(cfg['source'],sha(HOME/old.ID/'summary.json'))
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        data = read(P/'scores.json')
        control = read(HOME/old.ID/'scores.json')
        self.assertEqual(data['selected'],control['selected'])
        h = sha256((json.dumps(data['selected'],allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))
        result = study.summarize(data['selected'],data['rows'],control['rows'])
        self.assertEqual(dict(result,lock=sha(P/'lock.json'),scores=sha(P/'scores.json')),read(P/'summary.json'))
        self.assertEqual(result['comparisons'],25)
        self.assertFalse(result['authority'] or result['qualification'] or result['independent_trials'])
        bad = deepcopy(data['rows'])
        bad['probe_0_0']['nominal']['nominal']['frames']['478']['left']['mm'] += .01
        with self.assertRaises(ValueError):
            study.summarize(data['selected'],bad,control['rows'])
