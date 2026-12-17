"""Exercise translation, ambiguity, missing optical evidence and the locked replay."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_hold_contour as experiment
import phase4_hold_contour_fit as fit
from test_phase4_hold_local import verify


class ContourTest(unittest.TestCase):
    def test_image_only(self):
        img = np.zeros((*fit.SIZE,3),np.uint8)
        shape = np.zeros((61,61),np.uint8)
        shape[9:40,14:32] = shape[29:48,21:49] = 255
        model = fit.Localizer(np.stack([shape]*4))
        self.assertEqual(model.locate(img),[None]*4)
        for x,y in [(112,109),(252,205)]:
            img.fill(0)
            img[y-30:y+31,x-30:x+31][shape>0] = (219,107,122)
            np.testing.assert_allclose(model.locate(img),[[x,y]]*4,atol=.001)
        img[50:111,50:111][shape>0] = (219,107,122)
        self.assertEqual(model.locate(img),[None]*4)
        with self.assertRaises(ValueError):
            model.locate(img[1:])

    def test_veto(self):
        source = np.zeros((4,4,2))
        seen,mask = np.ones((4,4),bool),np.zeros(fit.SIZE)
        seen[1,2] = False
        reader = SimpleNamespace(unpack=lambda p:(source,seen,mask))
        locator = SimpleNamespace(locate=lambda rgb:[[112,111], [112,120],None,[112,140]])
        xy,valid,m,_ = fit.corrected(reader,None,None,locator)
        self.assertIs(m,mask)
        self.assertFalse(source.any())
        self.assertTrue(seen[2,2])
        self.assertEqual(valid[:,2].tolist(),[True,False,False,True])
        self.assertTrue(valid[:,[0,1,3]].all())
        self.assertEqual(xy[0,2].tolist(),[112,111])
        self.assertFalse(xy[:,[0,1,3]].any())
        with self.assertRaises(ValueError):
            experiment.residuals([None]*3,np.zeros((4,2)))
        with self.assertRaises(ValueError):
            experiment.errors([[None,None,None,float('nan')]])

    def test_ambiguous_or_weak(self):
        plane = np.zeros((35,35))
        plane[10,10] = .79
        self.assertIsNone(fit.peak(plane))
        plane[10,10] = .94
        plane[10,15] = .92
        self.assertIsNone(fit.peak(plane))
        plane[10,15] = 0.
        self.assertEqual(fit.peak(plane),[40.,40.])

    def test_complete_replay(self):
        rows,r = verify(self,experiment,'ebaba5ec3fbdd3e415b977f5a572696adefbaabcca86f1d0b232087ae492dc94')
        self.assertEqual(r['near_verified'],185)
        self.assertTrue(r['improved'])
        self.assertEqual(r['near_px']['valid'],828)
        self.assertLess(r['near_px']['maximum'],.34)
        self.assertEqual(r['complete'],13)
        self.assertFalse(r['endpoint'] or r['available'])
        self.assertEqual(list(r['column14'].values()),[828,828,812,812,778])
        self.assertEqual(r['stages']['advanced']['actions'],dict(missing=16,in_band=13,overstretch_veto=5))
        self.assertEqual(r['stages']['near']['mismatches'],1)
        self.assertGreater(r['stages']['arrival']['max_ms'],200.)
        rows[experiment.NAMES[0]]['advanced']['errors_px'].pop()
        with self.assertRaises(ValueError):
            experiment.summarize(rows)


if __name__=='__main__':
    unittest.main()
