"""Check signed motion diagnostics and their separation from all observed input rows."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_inner_ceiling as study
from phase4_inner_ceiling import HOME,ROOT,profile,prior,read,sha

P = HOME/study.ID
PIN = '3fdfb3c00feb9d77d199a37ccaf6e2c09a8cd9a51cb3a150097f95ae5d0a5b81'


class InnerCeilingTests(unittest.TestCase):
    def test_gauge_sign_and_drift(self):
        r = dict(left=.2,right=.1)
        shifts = np.array([[.1,.1,.04,-.2]]*4)
        y = study.methods(r,shifts)
        expected = dict(jaw=[.2,.1,.3],inner=[.16,.2,.3],surface=[.06,.3,.3])
        for m,v in expected.items():
            np.testing.assert_allclose([a['mm'] for a in y[m]],v,rtol=0.,atol=1.e-12)
        shifts[:2,1] = -.45
        self.assertEqual(study.methods(r,shifts)['inner'][1]['action'],'dispersion')
        shifts[2,1] = np.nan
        with self.assertRaises(ValueError):
            study.methods(r,shifts)

    def test_physical_results_never_in_prediction_ledger(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        self.assertEqual(cfg['source'],sha(HOME/study.pair.ID/'summary.json'))
        data = read(P/'scores.json')
        results = data.pop('results')
        h = sha256((json.dumps(data,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))
        optics = read(HOME/profile.ID/'scores.json')
        base = read(HOME/prior.ID/'scores.json')['rows']
        for r,b,q in zip(data['rows'],base,optics['rows'],strict=True):
            self.assertEqual(r,dict(b,left=q['left'],right=q['result']['mm']))
        s = study.summarize(data['rows'],results,optics)
        self.assertEqual(dict(s,lock=sha(P/'lock.json'),scores=sha(P/'scores.json')),read(P/'summary.json'))
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        bad = deepcopy(results)
        bad[0]['chords'][0]['action'] = 'unknown'
        with self.assertRaises(ValueError):
            study.summarize(data['rows'],bad,optics)
