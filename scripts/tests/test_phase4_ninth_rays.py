"""Projection accuracy, motion and rejected rays remain separate from optical detection."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_ninth_rays as study
from phase4_ninth_rays import HOME,ROOT,read,sha

P = HOME/study.ID
PIN = '42b7daf7b22e24afef3674bb5daabec39f25e52bcc3820cd651b628901fe8038'


class NinthRayTests(unittest.TestCase):
    def test_motion_is_row_matched(self):
        x = np.zeros((2,4,3))
        x[:,:,2] = .13
        x[1,:,0] = .001
        pair = [dict(uv=(study.K[2:]-study.K[:2]*p[:,:2]/p[:,2:]).tolist(),xyz=p.tolist(),blank=True)
                for p in x]
        pair[1]['xyz'][2][0] += .0002
        pair[0]['xyz'][0] = [0.]*3
        pair[1]['uv'][3][0] += 4.5*study.SCALE
        out = study.assess(pair,x,[1.,0.,0.])
        self.assertEqual(out['rows'],[5,6,7])
        self.assertEqual(out['close'],[5,6])
        np.testing.assert_allclose(out['motion_mm'],[0.,.2],atol=1.e-12)
        pair[0]['blank'] = False
        with self.assertRaises(ValueError):
            study.assess(pair,x,[1.,0.,0.])

    def test_independent_grade_and_frame_ledger(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        cfg = read(P/'start.json')
        for f,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),h,f)
        for j,(n,h) in study.MODELS.items():
            self.assertEqual(sha(HOME/n/'summary.json'),h)
            self.assertEqual(cfg['models'][str(j)],sha(HOME/n/'profile.json'))
        data = read(P/'scores.json')
        truth = data.pop('truth')
        h = sha256((json.dumps(data,allow_nan=False,indent=2)+'\n').encode()).hexdigest()
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=h))
        images = read(HOME/study.prior.ID/'scores.json')['rows']
        reference = read(HOME/study.profile.ID/'scores.json')['rows']
        for a,b,c in zip(data['rows'],images,reference,strict=True):
            self.assertEqual(a['images'],b['images'])
            for k in ('slot','group','tick'):
                self.assertEqual(a[k],c[k])
        s = study.summarize(data,truth)
        self.assertEqual(dict(s,lock=sha(P/'lock.json'),scores=sha(P/'scores.json')),read(P/'summary.json'))
        self.assertEqual(s['results']['all']['9']['pairs'],262)
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        bad = deepcopy(truth)
        bad[0]['9']['close'] = [99]
        with self.assertRaises(ValueError):
            study.summarize(data,bad)
