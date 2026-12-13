"""Fail-closed controls for narrow ECM measurements and the camera boundary."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/vision'))
import phase4_narrow_observer as n
import phase4_narrow_channel as ipc


def calibrated():
    return dict(variant='current',cutoff=.5,line=[1.,0.],limits=dict(distal=.21,approach=.4))


def full():
    return dict(bound=True,initial=False,probabilities={'current':.2},mm=9.,
                wall='FULL',prefix=9,previous_supported=True,banks_mm=[8.92,9.08])


class Narrow(unittest.TestCase):
    def test_current_veto_never_upgrades_a_missing_or_partial_measurement(self):
        self.assertTrue(n.decide(full(),calibrated())['candidate'])
        for bad in [dict(bound=False),dict(wall='UNKNOWN'),dict(wall='PARTIAL'),
                    dict(prefix=8),dict(mm=None),dict(mm=8.7),dict(mm=9.4),
                    dict(banks_mm=None),dict(banks_mm=[8.5,9.5]),
                    dict(previous_supported=False),dict(probabilities={'current':None}),
                    dict(probabilities={'current':float('nan')}),dict(probabilities={'current':.5})]:
            self.assertFalse(n.decide(dict(full(),**bad),calibrated())['candidate'])
        self.assertFalse(n.decide(full(),dict(calibrated(),limits={'distal':.251}))['candidate'])
        self.assertFalse(n.decide(full(),None)['candidate'])
        self.assertEqual(n.decide(dict(full(),prefix=7,mm=7.,banks_mm=[7.,7.]),calibrated())['decision'],'BELOW')
        self.assertEqual(n.decide(dict(full(),prefix=7,mm=8.7),calibrated())['decision'],'UNKNOWN')

    def test_features_do_not_invent_previous_exposures(self):
        a,b = np.arange(16),np.ones(16)
        self.assertIsNone(n.descriptor(a,None,'previous_current'))
        self.assertIsNone(n.descriptor(a[:-1],b,'current'))
        np.testing.assert_array_equal(n.descriptor(a,b,'previous_current'),np.r_[a,b,a-b])
        np.testing.assert_array_equal(n.descriptor(a,None,'current'),a)

    def test_parent_rejects_stale_or_late_bindings(self):
        arrays = (np.zeros((8,8),np.uint8),)
        response = dict(full(),digest=n.fingerprint(arrays),candidate=True,head='clean')
        fake = type('CameraMock',(),dict(buffer=arrays,proc=type('Proc',(),dict(stdin=None,stdout=None)),fault=False))()
        with patch.object(ipc,'write'),patch.object(ipc,'receive',return_value=response.copy()),\
                patch.object(ipc,'perf_counter_ns',side_effect=[0,200000001]):
            row = ipc.Camera.read(fake,arrays)
            self.assertTrue(row['late'] and fake.fault)
            self.assertEqual(row['result']['head'],'unknown')
            self.assertFalse(row['result']['candidate'] or row['result']['bound'])
        with patch.object(ipc,'write'),patch.object(ipc,'receive',return_value=dict(response,digest='replay')):
            with self.assertRaises(ValueError):
                ipc.Camera.read(fake,arrays)

    def test_worker_does_not_read_a_scene(self):
        for event in ('open','os.scandir','socket.connect','subprocess.Popen'):
            with self.assertRaises(PermissionError):
                ipc.restricted(event,())
        rgb = np.zeros((*n.SHAPE,3),dtype=np.uint8)
        z = np.zeros(n.SHAPE,dtype='<f4')
        with ipc.channel() as cam:
            cam.reset()
            for _ in range(2):
                r = cam.read((rgb,z,z>0))
                self.assertFalse(r['result']['bound'] or r['result']['candidate'])
                self.assertEqual(r['result']['decision'],'UNKNOWN')

    def test_measured_load_screen_was_locked_before_use(self):
        root = ROOT/'validation/task/phase4_load_screen_v1'
        from hashlib import sha256
        def sha(p):
            return sha256(p.read_bytes()).hexdigest()
        result = json.loads((root/'summary.json').read_bytes())
        self.assertEqual(sha(root/'lock.json'),result['lock_sha256'])
        for f,pin in json.loads((root/'lock.json').read_bytes()).items():
            self.assertEqual(sha(root/f),pin)
        self.assertTrue(result['passed'] and result['measured_loads_passed'])
        self.assertEqual(result['span_available'],40)
        self.assertEqual(len(result['episodes']),8)
        self.assertTrue(all(p['matched'] for p in result['pairs']))
        for row in result['episodes']:
            self.assertEqual(len(row['reviews']),5)
            self.assertTrue(all(x['correct'] for x in row['reviews']))
            self.assertTrue(all(x['max_error_um']<=2 and x['postload_drift_um']<=2
                                for x in row['plateaus'].values()))


if __name__=='__main__':
    unittest.main()
