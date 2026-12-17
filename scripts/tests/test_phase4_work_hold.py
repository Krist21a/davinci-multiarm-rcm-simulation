"""Check simultaneous WORK ray sampling and post-lock projection statistics."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_work_hold as study
from test_phase4_post_hold import verified


class WorkHoldTest(unittest.TestCase):
    def test_rays(self):
        h,w = study.work.SHAPE
        y,x = [study.axis(n) for n in (h,w)]
        for indices,n in ((y,h),(x,w)):
            exact = (np.arange(512)-255.5)*study.work.FOCAL/study.FOCUS+(n-1)*.5
            self.assertTrue(np.array_equal(indices,np.rint(exact)))
            self.assertTrue(np.array_equal(indices+indices[::-1],np.full(512,n-1)))
        rgb = np.zeros((h,w,3),np.uint8)
        z = np.full((h,w),.1,np.float32)
        rgb[y[4],x[2]] = [45,32,29]
        z[y[4],x[2]] = 0.
        a,b = study.sample((rgb,z))
        self.assertEqual(a[4,2].tolist(),[45,32,29])
        self.assertEqual(b[4,2],0.)
        self.assertEqual(np.count_nonzero(a),3)
        with self.assertRaises(ValueError):
            study.sample((rgb,z[:-1]))

    def test_depth_sign_and_invalid(self):
        z = np.full((5,5),.08)
        xyz = np.zeros((14,24,3))
        xyz[:,:,2] = .10
        pose = np.eye(3),np.zeros(3)
        d = study.projection(xyz,pose,z,10.)
        self.assertTrue(np.allclose(d,-20.))
        z[2,2] = 0.
        self.assertEqual(study.projection(xyz,pose,z,10.),[[None]*4]*4)
        xyz[5,14,0] = -.1
        with self.assertRaises(ValueError):
            study.projection(xyz,pose,z,10.)

    def test_work(self):
        rows,r = verified(self,study,'e418bf6fbcdb1f732c313ebb0957c5f4b15465ea48f0272a4a899427ca2e894d')
        self.assertFalse(r['passed'])
        for role,n in [('reference',16),('post',12),('uncut',16)]:
            self.assertEqual(r[role]['actions'],{'missing':n})
        for view in ('work','review'):
            columns = r['projected'][view]
            self.assertEqual(columns['22']['valid'],112)
            self.assertEqual(columns['22']['near'],112)
            self.assertLess(columns['22']['median_mm'],-40.)
            self.assertEqual([columns[k]['near'] for k in ('9','14')],[0,0])
        bad = deepcopy(rows)
        del bad[study.NAMES[0]]['depth_mm']['post']
        with self.assertRaises(ValueError):
            study.summarize(bad)


if __name__=='__main__':
    unittest.main()
