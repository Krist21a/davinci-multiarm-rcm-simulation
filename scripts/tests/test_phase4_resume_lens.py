"""The V9 late shutter starts on NORMAL even after an immediately preceding WORK exposure."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_resume_lens as lens


class Sensor:
    visionfloatparam_perspective_angle = 1

    def __init__(self):
        self.data = lens.NORMAL.copy()
        self.stamp = 1.

    def getSimulationTime(self):
        return self.stamp

    def getVisionSensorRes(self,h):
        return [self.data[k] for k in ('width','height')]

    def setIntArray2Property(self,h,key,value):
        self.data.update(width=value[0],height=value[1])

    def getObjectFloatParam(self,h,key):
        return self.data['angle']

    def setObjectFloatParam(self,h,key,value):
        self.data['angle'] = value

    def getBoolProperty(self,h,key):
        return self.data['omit']

    def setBoolProperty(self,h,key,value):
        self.data['omit'] = value


class RestartLens(unittest.TestCase):
    def test_two_fresh_shutters(self):
        sim = Sensor()
        for _ in range(2):
            record = {}
            with lens.window(sim,0,record):
                self.assertEqual(sim.data,lens.WORK)
            self.assertEqual(sim.data,lens.NORMAL)
            lens.validate(record,sim.stamp)
            sim.stamp += .05
            with self.assertRaises(ValueError):
                lens.validate(record,sim.stamp)

    def test_error_and_clock_drift(self):
        sim = Sensor()
        with self.assertRaisesRegex(RuntimeError,'no frame'):
            with lens.window(sim,0,{}):
                raise RuntimeError('no frame')
        self.assertEqual(sim.data,lens.NORMAL)
        with self.assertRaises(ValueError):
            with lens.window(sim,0,{}):
                sim.stamp += .05
        self.assertEqual(sim.data,lens.NORMAL)
        sim.data.update(lens.WORK)
        with self.assertRaises(ValueError):
            with lens.window(sim,0,{}):
                self.fail('opened on the wrong lens')
