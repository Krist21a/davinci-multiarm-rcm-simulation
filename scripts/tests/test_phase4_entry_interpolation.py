"""Forbid interpolating through a hole, a different surface, or a colour boundary."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_entry_interpolation as study
from phase4_entry_interpolation import read,sha
from phase4_entry_interpolation_worker import sample


class EntryInterpolation(unittest.TestCase):
    def setUp(self):
        self.xy = np.array([-.2,.4])
        self.z = np.full((3,3),.12)
        self.z[2,:] += .001
        self.z[:,0] -= .0002
        self.mask = np.zeros((3,3),dtype=int)
        self.rgb = np.zeros((3,3,3),dtype=np.uint8)

    def apply(self,mode,raw=None):
        return sample(self.xy,self.z if raw is None else raw,self.z,self.mask,self.rgb,mode)

    def test_known_linear_ramp(self):
        self.assertAlmostEqual(self.apply('nearest'),.12)
        self.assertAlmostEqual(self.apply('bilinear'),.12036)
        self.assertAlmostEqual(self.apply('axis'),.1204)
        self.xy[0] = .6
        with self.assertRaises(ValueError):
            self.apply('bilinear')

    def test_no_bridging(self):
        for mode in ('bilinear','axis'):
            for v in (0.,.30,np.nan,.131):
                raw = self.z.copy()
                raw[2,1] = v
                self.assertEqual(self.apply(mode,raw),.12)
            self.mask[0,0] = 1
            self.assertEqual(self.apply(mode),.12)
            self.mask.fill(0)
            self.rgb[2,1] = 1
            self.assertEqual(self.apply(mode),.12)
            self.rgb.fill(0)
        self.z[1,1] = 0.
        self.assertEqual(self.apply('bilinear'),0.)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'825042fb19ec039ebebc6508c9e689045fe88ac4299bcf7cc6fb89f5d1cbb2f8')
        self.assertEqual(sha(root/'lock.json'),'7b0dca7742430062bb01e9ea933b3a8198dd65b853d16b63c63e7cad6c900a29')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual(report['counts'],dict(pair=44,second=39,third=38,fourth=27,fifth=19))
        self.assertEqual(report['chosen'],'axis')
        self.assertEqual([s['accepted'] for s in report['stats'].values()],[41,42,44])
        self.assertEqual(report['stats']['axis']['false_intact'],0)
