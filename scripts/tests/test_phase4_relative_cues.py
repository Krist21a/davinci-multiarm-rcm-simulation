"""Covariance and missing information must remain visible in the development comparison."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_relative_cues_replay as replay
from phase4_relative_cues_replay import camera,read,sha


class RelativeCues(unittest.TestCase):
    def test_covariance_and_disagreement(self):
        r = dict(consistent=True,disagreement_mm=.1,ranges=[.7,.75,3.75],sigma_mm=.01)
        fit = dict(offset_mm=[0.,0.,3.],cov_mm2=np.diag([.005,.004,.006]).tolist())
        w = camera.combine(r,fit,3)
        self.assertAlmostEqual(sum(w['weights']),1.)
        self.assertTrue(.7<=w['mm']<=.75 and w['nis']>=0.)
        other = camera.combine(dict(r,sigma_mm=.2),fit,3)
        self.assertGreater(other['weights'][0],w['weights'][0])
        self.assertGreater(other['sigma_mm'],w['sigma_mm'])
        for change in (dict(consistent=False),dict(disagreement_mm=.41),dict(sigma_mm=np.nan)):
            with self.assertRaises(ValueError):
                camera.combine(dict(r,**change),fit,2)
        with self.assertRaises(ValueError):
            camera.combine(r,dict(fit,cov_mm2=np.ones((3,3)).tolist()),3)

    def test_full_evaluation(self):
        root = replay.HOME/replay.ID
        self.assertEqual(sha(root/'summary.json'),'42a6aa2ab1e9a0ad0d829c05aafddd1620393d5a5866606b4097d2efa3e2c2ee')
        self.assertEqual(sha(root/'lock.json'),'bb1bfcb23d6973eae812a7b398c79fd2ef48b5d865d6dbb061b06870d6e3f705')
        self.assertEqual(sha(root/'fit.json'),'3a491f604ecdb5ce23f1815c8948b74a5d4f253cc26a43e3d57e0d8d22f87358')
        self.assertEqual(read(root/'start.json'),replay.registration())
        self.assertEqual(sha(root/'start.json'),read(root/'lock.json')['start'])
        rows = read(root/'scores.json')
        summary = replay.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(summary,scores=sha(root/'scores.json'),
                         lock=sha(root/'lock.json')))
        self.assertEqual((summary['frames'],summary['stats']['3']['conflicts'],summary['heading']['lost']),
                         (164,9,8))
        self.assertFalse(summary['passed'] or summary['qualification'] or summary['authority'])
        bad = deepcopy(rows)
        next(s for r in bad.values() for s in r['shots'].values() if 'error' in s)['three'] = 0.
        with self.assertRaises(ValueError):
            replay.summarize(bad)
