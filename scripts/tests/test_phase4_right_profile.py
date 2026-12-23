"""Exercise contour observability, calibration and the blind image ledger."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_right_profile_audit as study
from phase4_right_profile_audit import HOME,ROOT,eye,read,sha

P = HOME/study.ID
PIN = 'c2c0581f1e0174ed2ed091129ad9fcc95a4f74ac50fd0d30c42d28dfd7fd9b18'


class RightProfileTests(unittest.TestCase):
    def test_mask_and_disagreement(self):
        base = np.array([np.full(1280,350),np.full(1280,420)])
        ok = np.ones(1280,bool)
        a,b = (980,base,ok),(977,base-3,ok)
        self.assertEqual(eye.shifts(a,b),[3.]*4)
        self.assertEqual(eye.shifts(b,a),[-3.]*4)
        self.assertIsNone(eye.shifts(None,b))
        self.assertIsNone(eye.shifts(a,(951,base,ok)))
        lost = ok.copy()
        lost[1050:1070] = False
        self.assertIsNone(eye.shifts(a,(980,base,lost)))
        changed = base.copy()
        changed[0,1065] -= 8
        self.assertIsNone(eye.shifts(a,(980,changed,ok)))
        gains = eye.calibrate([[6.]*4]*4)
        self.assertEqual(eye.estimate([3.]*4,gains)['mm'],.75)
        self.assertIsNone(eye.estimate([3.,3.,3.,4.],gains)['mm'])
        with self.assertRaises(ValueError):
            eye.calibrate([[6.,5.,5.,np.nan]]*4)

    def test_no_reused_calibration_or_hidden_observation(self):
        cfg = read(P/'start.json')
        self.assertEqual(sha(P/'summary.json'),PIN)
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        for g,h in cfg['parents'].items():
            self.assertEqual(sha(HOME/g/'summary.json'),h)
        data = read(P/'scores.json')
        truth = data.pop('truth')
        self.assertEqual(data['witness'],sha(HOME/study.trial.ID/'audit/lock.json'))
        digest = sha256((json.dumps(data,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=digest))
        s = study.summarize(data['rows'],truth,cfg['scale'])
        self.assertEqual(dict(s,lock=sha(P/'lock.json'),scores=sha(P/'scores.json'),
            verification=sha(HOME/study.trial.ID/'audit/summary.json')),read(P/'summary.json'))
        self.assertFalse(s['qualification'] or s['authority'] or s['independent_trials'])
        self.assertEqual(sum(s['results'][g]['n'] for g in study.GROUPS[:4]),245)
        bad = deepcopy(data['rows'])
        bad[0]['pair'] = cfg['scale']['images'][0]
        with self.assertRaises(ValueError):
            study.summarize(bad,truth,cfg['scale'])
