"""Exercise the packed, unlabelled camera boundary without simulating a controller."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for directory in ('task','vision'):
    sys.path.insert(0, str(ROOT/'scripts'/directory))
import phase4_camera_packet as packet
import phase4_sensor as registered


class Lens:
    visionfloatparam_perspective_angle = 1

    def __init__(self):
        self.size, self.angle = [4,3], .55
        self.clock = 1.
        self.image = None

    def getSimulationTime(self):
        return self.clock

    def getVisionSensorRes(self, cam):
        return self.size

    def getObjectFloatParam(self, cam, key):
        return self.angle

    def setObjectFloatParam(self, cam, key, angle):
        self.angle = angle

    def setIntArray2Property(self, cam, prop, size):
        self.size = list(size)

    def handleVisionSensor(self, cam):
        w,h = self.size
        colors = np.zeros((h,w,3), np.uint8)
        colors[0,0] = [1,2,3]
        colors[-1,-1] = [4,5,6]
        z = np.full((h,w), .128, np.float32)
        z[0,:7] = [np.nan,np.inf,-.1,0,.3,.2999999,.000001]
        self.image = colors.tobytes(),z.tobytes()

    def getVisionSensorImg(self, cam):
        return self.image[0],self.size

    def getVisionSensorDepth(self, cam, mode):
        if mode != 1:
            raise AssertionError('expected metric depth')
        return self.image[1],self.size


class Intercepted(Exception):
    pass


def historical(sim, role):
    # Stop the registered acquisition at the exact pre-compression boundary.
    with TemporaryDirectory() as temp:
        w = SimpleNamespace(cam=13, sim=sim, far=.30, markers=[], target_of=lambda _:0,
                            view=None, camera=lambda:(None,None),args=SimpleNamespace(out=Path(temp)))
        p = SimpleNamespace(q=lambda:np.zeros(6), grip=lambda:np.zeros(2), closed=lambda:True, safe=lambda:True)
        trial = SimpleNamespace(w=w,port=p,plan={'views':{'ecm_'+role:0}})
        spec = registered.base.load(ROOT/'config/task/phase4_plain_pairs_v1.json')
        save = Mock(side_effect=Intercepted)
        with patch.object(registered.np,'savez_compressed',save):
            try:
                registered.capture(trial, {'captures':{}}, role, np.random.default_rng(71), spec)
            except Intercepted:
                return tuple(save.call_args.kwargs[k] for k in ('rgb','depth','valid'))
        raise AssertionError('unexpected native capture')


class CameraPacket(unittest.TestCase):
    def test_paired_camera_ledger(self):
        folder = ROOT/'validation/task/phase4_camera_packet_v1'
        def digest(path):
            return sha256(path.read_bytes()).hexdigest()
        self.assertEqual(digest(folder/'summary.json'), '01f40f13e94a6733378b3d3480b1b97fdbca26e4084cc83f566106c0eee8847d')
        report = json.loads((folder/'summary.json').read_bytes())
        lock = json.loads((folder/'lock.json').read_bytes())
        stage = json.loads((folder/'start.json').read_bytes())
        self.assertEqual(report['lock'], digest(folder/'lock.json'))
        self.assertEqual(lock['start'], digest(folder/'start.json'))
        self.assertEqual(list(lock['files']), [f'family_{i:03d}' for i in range(4)])
        for name,pin in stage['sources'].items():
            self.assertEqual(digest(ROOT/name),pin)
        self.assertTrue(report['passed'] and report['posthoc'])
        self.assertFalse(report['online'] or report['qualification'] or report['new_families'])
        self.assertEqual(report['digests'],320)
        self.assertFalse(report['issues'])
        for role in ('work','review'):
            metrics = report['timing'][role]
            self.assertEqual(metrics['n'],160)
            self.assertEqual(metrics['late'],0)
            self.assertLessEqual(metrics['max_ms'],200.)

    def test_matches_native_capture_for_both_views(self):
        for role in ('work','review'):
            sim = Lens()
            stamp, arrays = packet.acquire(sim, 13, role, np.random.default_rng(71))
            self.assertEqual((stamp,sim.size,sim.angle), (1.,[4,3],.55))
            self.assertLess(arrays[0].strides[0], 0)
            normalized = packet.packet(role, arrays)
            for a,b in zip(normalized,historical(sim, role),strict=True):
                self.assertTrue(a.flags.c_contiguous)
                self.assertEqual(a.dtype,b.dtype)
                np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))
            self.assertFalse(normalized[2][-1,:6].any())
            self.assertEqual(normalized[0][-1,0].tolist(), [1,2,3])
            self.assertEqual(normalized[0][0,-1].tolist(), [4,5,6])

    def test_restore_on_broken_capture_and_latch_both_views(self):
        sim = Lens()
        cam = packet.Session(Mock(),Mock())
        cam.reset()
        with patch.object(sim,'getVisionSensorDepth',side_effect=OSError):
            with self.assertRaises(OSError):
                cam.capture(sim,13,'work',np.random.default_rng(71))
        self.assertEqual((sim.size,sim.angle),([4,3],.55))
        self.assertTrue(cam.failed)
        with self.assertRaises(packet.InvalidExposure):
            cam.read('review',2.,())
        cam.readers['review'].read.assert_not_called()

    def test_exposure_motion_or_inconsistent_channels(self):
        sim = Lens()
        with patch.object(sim,'getSimulationTime',side_effect=[0.,.05]):
            with self.assertRaises(packet.InvalidExposure):
                packet.acquire(sim,13,'work',np.random.default_rng(71))
        self.assertEqual((sim.size,sim.angle),([4,3],.55))
        with patch.dict(packet.VIEWS,work=(3,2,36)):
            rgb = np.ones((2,3,3),np.uint8)
            depth = np.full((2,3),.1,np.float32)
            valid = np.ones((2,3),bool)
            for bad in ((rgb,depth,~valid), (rgb,depth*0.,valid), (rgb,depth*np.nan,valid),
                        (rgb,depth,valid,depth), (rgb,depth.astype(float),valid)):
                with self.assertRaises(packet.InvalidExposure):
                    packet.packet('work',bad)

    def test_stale_and_overdue_calls_invalidate_both_readers(self):
        readers = [Mock(), Mock()]
        for obj in readers:
            obj.read.return_value = dict(result=dict(bound=True),ms=10.,late=False)
        cam = packet.Session(*readers)
        with patch.object(packet, 'packet', return_value=()):
            for bad in (1.,0.,True,float('nan')):
                cam.reset()
                self.assertTrue(cam.read('work',1.,())['bound'])
                with self.assertRaises(packet.InvalidExposure):
                    cam.read('review',bad,())
                self.assertTrue(cam.failed)
            readers[1].read.assert_not_called()
            cam.reset()
            with patch.object(packet,'perf_counter_ns',side_effect=[0,201000000]):
                call = cam.read('review',2.,())
            self.assertTrue(call['late'])
            self.assertIsNone(call['observation'])
            self.assertTrue(cam.failed)
            with self.assertRaises(packet.InvalidExposure):
                cam.read('work',3.,())


if __name__ == '__main__':
    unittest.main()
