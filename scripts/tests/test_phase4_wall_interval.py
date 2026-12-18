"""A wall solution must be unique, on-ray and supported by a physical chord."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','vision','learn','tests')]
import phase4_wall_interval as study
from phase4_wall_interval import eye,sha,read


class WallInterval(unittest.TestCase):
    def test_known_plane_and_chord(self):
        u,_,ray = np.eye(3)
        v = np.array([0.,.6,.8])
        lip = ray*.13
        far = lip+.008*v
        centre = lip+np.cross(u,v)*.0009+.0015*u
        axis,point = eye.solve(u,ray,far,centre,lip)
        np.testing.assert_allclose(axis,v,atol=1.e-10)
        np.testing.assert_allclose(point,lip,atol=1.e-10)
        with self.assertRaises(ValueError):
            eye.solve(u,ray,far,centre,lip+.002*ray)
        with self.assertRaises(ValueError):
            eye.solve(u,u,far,centre,lip)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'ead19be34599822dfdb4631710e574c0bd3f5cbfa18a078f339d2d0195e01c04')
        self.assertEqual(sha(root/'lock.json'),'10aebf17bf77faeedccd5cd9a3dda2605dcefe407bee889fcd911cdeddc42f89')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['frames'],report['measured'],report['covered']),(56,56,15))
        self.assertFalse(report['passed'] or report['authority'] or report['qualification'])
