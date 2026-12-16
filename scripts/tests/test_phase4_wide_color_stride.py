"""Uniform per-channel conversion cannot change depth or depend on slot identity."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_wide_color_stride as study
from phase4_wide_color_stride import read,sha,worker


class ColorStride(unittest.TestCase):
    def test_sealed(self):
        folder = study.HOME/study.ID
        plan,lock,rows,report = (read(folder/(name+'.json')) for name in ('start','lock','scores','summary'))
        self.assertEqual(plan['parent'],sha(study.BASE/'summary.json'))
        for path,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(sha(folder/'lock.json'),report['lock'])
        self.assertEqual(sha(folder/'scores.json'),report['scores'])
        for k,v in study.summary(rows).items():
            self.assertEqual(report[k],v,k)
        self.assertFalse(report['authority'] or report['new_families'] or report['qualification'])
        self.assertEqual(report['matched'],28)
        self.assertEqual(report['total'],2916)
        self.assertEqual(plan['colors'],[list(x) for x in study.COLORS])
        self.assertEqual(plan['phase'],'p11')
        self.assertEqual(plan['far'],.20)
        self.assertEqual(sum(report['histogram'].values()),729)
        self.assertEqual(report['eligible'],report['histogram']['4'])
        original = rows[study.SLOTS[0]]
        original[study.COLORS.index((.43,)*3)] = ['modified',None,None]
        with self.assertRaises(ValueError):
            study.summary(rows)
        self.assertEqual(sha(folder/'summary.json'),'b7d8318215343437f887ada5016325816bde61ce5bdb886399cbc2454f0cbcae')
        self.assertEqual(report['selection'],[.41,.41,.37])
        self.assertEqual(report['eligible'],5)
        self.assertEqual(report['neighbors'],0)
        self.assertLess(report['max_error_mm'],.205)

    def test_whole_frame(self):
        rgb = np.arange(512*512*3,dtype=np.uint8).reshape(512,512,3)
        z = np.linspace(.05,.299,512*512,dtype=np.float32).reshape(512,512)
        z[0,0:4] = [0.,.12,.20,.21]
        source = (rgb.copy(),z.copy())
        s = (.41,.41,.37)
        out,depth = worker.response(rgb,z,s)
        np.testing.assert_array_equal(out,np.rint(rgb*np.asarray(s)).astype(np.uint8))
        np.testing.assert_array_equal(depth,np.where(z<.2,z,np.float32(0.)))
        np.testing.assert_array_equal(source[0],rgb)
        np.testing.assert_array_equal(source[1],z)
        for a,b in zip(worker.response(rgb,z,(.6,.3)),worker.NATIVE(rgb,z,(.6,.3)),strict=True):
            np.testing.assert_array_equal(a,b)
        for invalid in ((.42,.42,.42),(.41,.41),(.41,.41,float('nan'))):
            with self.subTest(s=invalid),self.assertRaises(ValueError):
                worker.response(rgb,z,invalid)

    def test_color_neighbours(self):
        self.assertEqual(len(set(study.COLORS)),729)
        self.assertEqual(len(set(study.neighbors((.43,)*3))),6)
        self.assertEqual(len(set(study.neighbors((.35,)*3))),3)
        self.assertTrue(all(sum(x!=.43 for x in p)==1 for p in study.neighbors((.43,)*3)))


if __name__=='__main__':
    unittest.main()
