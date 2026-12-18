"""Do not promote a missing image response to a signed motion result."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_hold_scale_challenge as exp


class ScaleControl(unittest.TestCase):
    def test_axis_and_sign(self):
        xyz = np.zeros((4,4,3))
        xyz[:,:,2] = .12
        xyz[:,0,0] = -.006
        xyz[:,2,0] = .006
        anchor = dict(facts=dict(xyz=xyz))
        for pct,action in ((2,'overstretch_veto'),(-2,'would_pull')):
            mm,label = exp.expected(anchor,pct)
            self.assertAlmostEqual(mm,-.12*pct)
            self.assertEqual(action,label)
        xyz[:2,0,2] = 0.
        with self.assertRaisesRegex(ValueError,'unsupported source'):
            exp.expected(anchor,2)

    def test_zero_depth_outside_sensor(self):
        rgb = np.full((*exp.SHAPE,3),77,np.uint8)
        z = np.full(exp.SHAPE,.1,np.float32)
        image,depth = exp.stretch((rgb,z),-15)
        self.assertTrue(np.all(depth[:,[0,-1]]==0.))
        self.assertTrue(np.all(image[:,[0,-1]]==0))
        self.assertTrue(np.array_equal(image[:,:,0]>0,depth>0))
        self.assertTrue(np.all(z==.1))
        with self.assertRaisesRegex(ValueError,'transform'):
            exp.stretch((rgb,z),0)

    def test_sealed_scale_challenge(self):
        p = exp.HOME/exp.ID
        self.assertEqual(exp.sha(p/'summary.json'),'df39714147b953534704afad524a95c049a9dda046dd574f06de88150e9d3c23')
        self.assertEqual(exp.read(p/'start.json'),exp.plan())
        self.assertEqual(exp.read(p/'lock.json')['start'],exp.sha(p/'start.json'))
        rows = exp.read(p/'scores.json')
        s = exp.read(p/'summary.json')
        self.assertEqual(s,dict(exp.summarize(rows),scores=exp.sha(p/'scores.json'),lock=exp.sha(p/'lock.json')))
        self.assertEqual(s['total']['native'],dict(correct=15,abstain=49))
        self.assertEqual(s['total']['calibrated'],dict(correct=16,abstain=48))
        self.assertFalse(s['physical'] or s['authority'] or s['qualification'])
        for pct,counts in s['by_percent'].items():
            self.assertEqual(counts['calibrated'],dict(correct=8) if abs(int(pct))==2 else dict(abstain=8))
