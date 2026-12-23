"""Native optical buffer size, independent noise, and restoration even after a failed render."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
from test_phase4_full_field import Camera
from test_phase4_view_shutter import Sim,I
import check_phase4_parked_sensor as study
from check_phase4_parked_sensor import sensor,HOME,read,sha

P = HOME/study.ID


class Diagnostic(Camera,Sim):
    objintparam_visibility_layer = 3
    visionfloatparam_near_clipping = 4
    visionfloatparam_far_clipping = 5
    simulation_stopped = 0

    def getSimulationState(self):
        return 1

    def getObjectParent(self,h):
        return 7

    def getExplicitHandling(self,h):
        return 1

    def getObjectInt32Param(self,h,key):
        return 0

    def getBoolProperty(self,h,key):
        return key=='omitPacket1'

    def getObjectMatrix(self,h,other):
        return I

    def getObjectFloatParam(self,h,key):
        return {17:self.angle,4:.002,5:.30}[key]

    def getVisionSensorImg(self,h):
        a = np.zeros((*self.size[::-1],3),np.uint8)
        a[-1,0] = (12,22,17)
        return a.tobytes(),self.size

    def getVisionSensorDepth(self,h,unit):
        return np.full(self.size[::-1],.14,'<f4').tobytes(),self.size


class ParkedSensorTests(unittest.TestCase):
    def test_stopped_receipts(self):
        self.assertEqual(sha(P/'summary.json'),'07bd3ece41da8a2b32f59e36dac12a7260c211d13ceef9097423fe809d31b6c5')
        cfg = read(P/'registration.json')
        self.assertEqual(cfg,study.plan())
        proof = read(P/'check.json')
        self.assertEqual(proof['start'],sha(P/'registration.json'))
        self.assertEqual(proof['script'],cfg['shutter'])
        rows = read(P/'renders.json')['rows']
        result = study.summarize(rows,proof)
        self.assertEqual(dict(result,installation=sha(P/'check.json'),renders=sha(P/'renders.json')),
                         read(P/'summary.json'))
        self.assertEqual(result['restored'],4)
        self.assertFalse(result['trajectories'] or result['authority'] or result['qualification'])
        rows[-1]['final']['stamp'] += .05
        with self.assertRaises(ValueError):
            study.summarize(rows,proof)

    def test_live_transport(self):
        sim = Diagnostic()
        with patch.dict(sensor.packet.VIEWS,work=sensor.WINDOW):
            for view in (sensor.NATIVE,sensor.WINDOW):
                data,r = sensor.render(sim,42,7,view,[12,353,0])
                rgb,z,mask = data
                self.assertEqual(rgb[0,0].tolist(),[12,22,17])
                self.assertEqual(z.shape,view[1::-1])
                self.assertTrue(mask.all() and abs(z.std()-.0005)<.00001)
                self.assertFalse(any(a.flags.writeable for a in data))
                self.assertEqual(sensor.lens(sim,42),sensor.REVIEW)
                self.assertEqual(sensor.packet.VIEWS['work'],sensor.WINDOW)
                self.assertEqual(r['initial'],r['final'])
                self.assertEqual(r['digest'],sensor.optics.fingerprint(data))

    def test_failed_read_restores_child(self):
        sim = Diagnostic()
        for name,value in (('handleVisionSensor',-1),('getVisionSensorImg',(b'',[2,3]))):
            with patch.object(sim,name,return_value=value),self.assertRaises(ValueError):
                sensor.render(sim,42,7,sensor.NATIVE,[12,353,2])
            self.assertEqual(sensor.lens(sim,42),sensor.REVIEW)
        with self.assertRaises(ValueError):
            sensor.render(sim,42,7,sensor.NATIVE,[12,353,2],stopped=True)
        with self.assertRaises(ValueError):
            sensor.render(sim,42,42,sensor.NATIVE,[12,353,2])
