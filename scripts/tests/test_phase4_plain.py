"""Sensor-only P1 negative controls and portable prediction seal checks."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('analysis', 'vision')]
import lock_phase4_plain_read as lock
import phase4_plain_read as reader
import phase4_plain_work as work


class Phase4Plain(unittest.TestCase):
    def test_archived_p1_is_exploratory(self):
        folder = ROOT/'validation/task/phase4_plain_read_v1'
        doc = json.loads((folder/'summary.json').read_text())
        receipt = json.loads((folder/'lock.json').read_text())
        self.assertEqual(lock.sha(folder/'lock.json'), doc['lock_sha256'])
        self.assertEqual(receipt, {k:lock.sha(folder/k) for k in ('registration.json', 'predictions.json')})
        self.assertEqual(lock.register(), json.loads((folder/'registration.json').read_text()))
        for k, pin in doc['sources'].items():
            self.assertEqual(lock.sha(ROOT/k), pin)
        pred = json.loads((folder/'predictions.json').read_text())
        self.assertEqual(len(pred), 8)
        self.assertTrue(doc['review_screen'])
        self.assertFalse(doc['calibrated_work'] or doc['optical_control'] or doc['qualification'])
        self.assertEqual(len(doc['pairs']), 4)
        for i, pair in enumerate(doc['pairs']):
            self.assertTrue(pair['matched'] and pair['same_history'] and pair['fk_mm'] <= .15)
            a, b = doc['episodes'][2*i:2*i+2]
            self.assertEqual(a['through_three_sha256'], b['through_three_sha256'])
            self.assertEqual({a['actual'], b['actual']}, {'PARTIAL', 'FULL'})
            for slot in (a, b):
                frames = pred[slot['name']]
                self.assertEqual(len(frames), 10)
                for call in slot['reviews']:
                    p = frames[call['key']]
                    self.assertLessEqual(p['ms'], 200)
                    self.assertEqual(call['actual'], [p['result']['verdict'], p['result']['prefix']])

    def exposure(self, along, slope=0.):
        rgb = np.zeros((420, 300, 3), 'u1')
        z = np.full((420, 300), .13, 'f4')
        valid = np.ones_like(z, bool)
        y, x = np.indices(z.shape)
        u, near = x-150, 390-y
        edge = np.where(abs(u) < 38, along+slope*u, 245)
        rgb[near <= edge] = [158, 61, 74]
        rgb[near <= edge-31] = [219, 107, 122]
        return rgb, z, valid

    def test_current_wall_reference_and_abstention(self):
        axis = reader.Datum(150, 390, 0., 54., .133)
        with patch.object(reader, 'datum', return_value=axis):
            ref = reader.read(*self.exposure(245))
            self.assertEqual(ref['verdict'], 'UNCUT')
            clean = self.exposure(92)
            self.assertEqual(reader.read(*clean)['verdict'], 'UNKNOWN')
            self.assertEqual(reader.read(*clean, ref)['prefix'], 9)
            self.assertEqual(reader.read(*self.exposure(100, -.2), ref)['verdict'], 'PARTIAL')
            self.assertEqual(reader.read(*self.exposure(100), ref)['verdict'], 'UNKNOWN')
            self.assertEqual(reader.read(*self.exposure(92, .15), ref)['verdict'], 'UNKNOWN')
            clean[2][:] = False
            self.assertEqual(reader.read(*clean, ref)['verdict'], 'UNKNOWN')
            rgb, z, valid = self.exposure(92)
            rgb[270:360, 120:180] = 0
            self.assertEqual(reader.read(rgb, z, valid, ref)['verdict'], 'UNKNOWN')

    def test_no_sheet_no_metal_no_decision(self):
        for w, h in ((1920, 1440), (2560, 1920)):
            image = np.zeros((h, w, 3), 'u1')
            depth = np.zeros((h, w), 'f4')
            valid = np.zeros((h, w), bool)
            self.assertFalse(work.work(image, depth, valid)['visible'])
            self.assertEqual(reader.read(image, depth, valid)['verdict'], 'UNKNOWN')


if __name__ == '__main__':
    unittest.main()
