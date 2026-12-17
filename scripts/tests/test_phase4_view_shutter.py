"""The second-return wide field uses a distinct, single-render image and the original noisy depth."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_view_shutter as shutter

FIRST = shutter.feedback.Exposure(17.65,353,0,7,(3.,0.,.08),True,True,2)
I = np.eye(3,4).ravel().tolist()


def proof(at=FIRST):
    return dict(target=8,sensor=7,parent=7,stamp=at.stamp,explicit=1,layer=0,size=[1280,960],
                angle=np.deg2rad(70.),near=.002,far=.30,head=I,matrix=I)


class Sim:
    renders = 0

    def handleVisionSensor(self,h):
        self.renders += 1
        return 0,[],[]

    def getVisionSensorImg(self,h):
        a = np.zeros((960,1280,3),np.uint8)
        a[-1,0] = (13,7,28)
        return a.tobytes(),shutter.SIZE

    def getVisionSensorDepth(self,h,unit):
        return np.full((960,1280),.14,'<f4').tobytes(),shutter.SIZE


class Shutter(unittest.TestCase):
    def test_witness(self):
        R,t = shutter.check_proof(proof(),FIRST,8)
        np.testing.assert_array_equal(R,np.eye(3))
        np.testing.assert_array_equal(t,np.zeros(3))
        for change in (dict(target=7),dict(parent=9),dict(size=[640,480]),dict(near=.01),
                       dict(stamp=18.),dict(explicit=0),dict(layer=1),dict(matrix=[0.]*12),
                       dict(matrix=[0.]*12,head=[0.]*12),dict(angle=np.deg2rad(36))):
            with self.assertRaises(ValueError):
                shutter.check_proof(dict(proof(),**change),FIRST,8)

    def test_single_shot(self):
        sim = Sim()
        at = FIRST
        eye = shutter.Wide(sim,8,lambda:at,81)
        with patch.dict(shutter.packet.VIEWS,wide=(1280,960,70)),patch.object(
                shutter,'witness',side_effect=lambda sim,instant,h:proof(instant)):
            (rgb,z,valid),first = eye.expose(at)
            self.assertEqual(sim.renders,1)
            self.assertEqual(rgb[0,0].tolist(),[13,7,28])
            self.assertTrue(valid.all() and abs(z.std()-.0005)<.00001)
            self.assertFalse(any(x.flags.writeable for x in (rgb,z,valid)))
            at = replace(FIRST,tick=355,epoch=1,stamp=17.75,ecm=(.5,-1.,.08))
            _,other = eye.expose(at)
            self.assertNotEqual(first['digest'],other['digest'])
            self.assertEqual(other['entropy'],[81,353,1])
            with self.assertRaises(ValueError):
                eye.expose(at)
            at = replace(at,tick=356,stamp=17.80)
            with self.assertRaises(ValueError):
                eye.expose(at)
            self.assertEqual(sim.renders,2)

    def test_no_motion_or_replay(self):
        for change in (dict(tick=352),dict(epoch=1),dict(ecm=(.5,-1.,.08)),dict(closed=False),
                       dict(parked=False),dict(closures=3)):
            at = replace(FIRST,**change)
            sim = Sim()
            eye = shutter.Wide(sim,8,lambda:at,81)
            with self.assertRaises(ValueError):
                eye.expose(at)
            self.assertEqual(sim.renders,0)
            self.assertTrue(eye.failed)
