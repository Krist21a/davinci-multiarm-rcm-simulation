"""Check both displacement hypotheses without treating either as a motion grant."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_centre_bounds_audit as study
from phase4_centre_bounds_audit import HOME,ROOT,profile,read,sha,eye

P = HOME/study.ID
PIN = '5ddca807f6f84747684d458b7091c498adb6fff52bece6b89184e93b9983eb83'


class CentreTests(unittest.TestCase):
    def test_station_geometry(self):
        for a,b in ((.3,.3),(.1,.3),(-.15,.16),(.11,.11),(0.,0.)):
            _,uniform,fixed = eye.changes(a,b)
            for line,y in ((uniform,(a-b)/2.),(fixed,0.)):
                p = np.interp([0.,8.,13.,21.],[0.,10.5,21.],[a,y,-b])
                np.testing.assert_allclose(line,[p[0]-p[2],p[1]-p[3],p[0]-p[3]],rtol=0.,atol=1.e-14)
        r = eye.predict([.10,.11],[.20]*4)
        self.assertEqual(r['votes']['separate'],eye.UNKNOWN)
        self.assertEqual(r['votes']['both'],eye.PULL)
        self.assertFalse(r['authority'])

    def test_ambiguity_preserved(self):
        self.assertEqual(eye.predict([.1]*2,[0.]*4)['votes']['both'],eye.NORMAL)
        for left,right in ((None,[0.]*4),([.16]*2,None),([0.]*2,[1.]*4),([.16]*2,[-.16]*4)):
            self.assertEqual(eye.predict(left,right)['votes']['both'],eye.UNKNOWN)
        for bad in ([1.,float('nan')],[0.,.07],[0.]):
            with self.assertRaises(ValueError):
                eye.predict(bad,[.3]*4)

    def test_frozen_votes_and_truth(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        base = HOME/profile.ID
        self.assertEqual(sha(base/'start.json'),cfg['source'])
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        raw = read(P/'scores.json')
        self.assertEqual(raw['witness'],sha(base/'lock.json'))
        h = sha256((json.dumps(raw,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))
        ref = read(base/'scores.json')
        s = study.summarize(raw['rows'],ref)
        self.assertEqual(dict(s,lock=sha(P/'lock.json'),scores=sha(P/'scores.json'),
            verification=sha(base/'summary.json')),read(P/'summary.json'))
        self.assertFalse(s['qualification'] or s['authority'] or s['independent_trials'])
        bad = deepcopy(raw['rows'])
        bad[0]['estimate']['votes']['both'] = 'invalid'
        with self.assertRaises(ValueError):
            study.summarize(bad,ref)
