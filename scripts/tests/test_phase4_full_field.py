"""A widened view must not modify the previous review or leave a different lens behind."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_full_field as optics


class Camera:
    visionfloatparam_perspective_angle = 17
    stamp = 24.75
    size = optics.REVIEW[:2]
    angle = optics.REVIEW[2]

    def getSimulationTime(self):
        return self.stamp

    def getVisionSensorRes(self,h):
        return self.size

    def getObjectFloatParam(self,h,key):
        return self.angle

    def setIntArray2Property(self,h,key,value):
        if key!='resolution' or h!=42:
            raise ValueError('wrong camera')
        self.size = value

    def setObjectFloatParam(self,h,key,value):
        if key!=17 or h!=42:
            raise ValueError('wrong camera')
        self.angle = value


class FullLens(unittest.TestCase):
    def test_change_and_restore(self):
        sim = Camera()
        item = {}
        with optics.full(sim,42,item):
            self.assertEqual(optics.lens(sim,42),optics.FIELD)
            self.assertFalse(item['restored'])
        self.assertTrue(item['restored'])
        self.assertEqual(optics.lens(sim,42),optics.REVIEW)
        with self.assertRaises(ValueError):
            with optics.full(sim,42,item):
                self.fail('reused receipt')

    def test_failure_restores(self):
        sim = Camera()
        item = {}
        with self.assertRaises(RuntimeError):
            with optics.full(sim,42,item):
                raise RuntimeError('capture failed')
        self.assertTrue(item['restored'])
        self.assertEqual(optics.lens(sim,42),optics.REVIEW)
        with self.assertRaises(ValueError):
            with optics.full(sim,42,{}):
                sim.stamp += .05
        self.assertEqual(optics.lens(sim,42),optics.REVIEW)
        sim.size = (640,480)
        with self.assertRaises(ValueError):
            with optics.full(sim,42,{}):
                self.fail('unknown surface')
