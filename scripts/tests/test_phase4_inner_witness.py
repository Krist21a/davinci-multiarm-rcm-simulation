"""Check signs, partial visibility and absence of invented support."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_inner_witness as study
from phase4_inner_witness import HOME,ROOT,profile,field,read,sha

P = HOME/study.ID
PIN = '1cee26014697bc32dfaa69931040376843793f261f217d16a6b401701705c7b0'


class InnerWitnessTests(unittest.TestCase):
    def test_motion_and_missing_data(self):
        a = np.zeros((4,4,3))
        a[:,:,2] = .1
        b = a.copy()
        b[:,1,0] = b[:,2,0] = .0002
        def sample():
            return study.measure(a,b,[1.,0.,0.],[.2]*2,[.0]*4)['sides']
        s = sample()
        self.assertEqual(s['left']['votes']['relative'],'in_band')
        self.assertEqual(s['right']['votes']['relative'],'would_pull')
        for x in s.values():
            self.assertEqual(x['votes']['joint'],study.UNK)
        b[0,1] = 0.
        self.assertEqual(sample()['right']['rows'],[5,6,7])
        a[1,1] = 0.
        self.assertIsNone(sample()['right']['median'])
        self.assertEqual(sample()['right']['votes']['relative'],study.UNK)
        b[1:3,2,0] = -.0002
        self.assertEqual(sample()['left']['votes']['relative'],study.UNK)
        with self.assertRaises(ValueError):
            study.evaluate([4,4,5],np.zeros(3),1,None,4)

    def test_optical_ledger(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        self.assertEqual(cfg['profile'],sha(HOME/profile.ID/'summary.json'))
        self.assertEqual(cfg['source'],sha(HOME/field.ID/'summary.json'))
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=sha(P/'scores.json')))
        rows = read(P/'scores.json')['rows']
        source = read(HOME/profile.ID/'scores.json')
        bounds = read(HOME/field.ID/'scores.json')['rows']
        s = study.summarize(rows,source,bounds)
        self.assertEqual(dict(s,lock=sha(P/'lock.json'),scores=sha(P/'scores.json')),read(P/'summary.json'))
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        self.assertEqual(s['results']['all']['n'],262)
        self.assertEqual(s['results']['last']['n'],4)
        self.assertEqual(s['results']['all']['paired'],0)
        # Separate evaluator-only comparison. Existing physical projections never enter measure().
        path = HOME/'phase4_inner_station_v1'/'scores.json'
        self.assertEqual(sha256(path.read_bytes()).hexdigest(),
                         '6b4b4c5bdec32af80a15a078ed910b9fe89f47dbb3d25888dff22ee5ed972cba')
        def key(r):
            return r['group'],r['slot'],r['tick']
        baseline = {key(t['frame']):t for t in read(path)['records']}
        matches = 0
        for v,r in zip(rows,source['rows'],strict=True):
            if key(r) not in baseline or not v['observed']:
                continue
            old = baseline[key(r)]
            self.assertEqual(old['frame']['images'],v['images'])
            self.assertEqual(old['common'][8],15)
            self.assertEqual(v['sides']['right']['rows'],[])
            matches += 1
        self.assertEqual(matches,196)
        bad = deepcopy(rows)
        bad[0]['sides']['right']['votes']['relative'] = 'in_band'
        with self.assertRaises(ValueError):
            study.summarize(bad,source,bounds)
