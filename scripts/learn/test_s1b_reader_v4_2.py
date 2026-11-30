"""Synthetic tests for the S1-B v4.2 feature-OOD reader wrapper."""
import math
import os
import pickle
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import s1b_reader_v4_2 as reader
from stage1_dval_metrics_v1 import ambiguity


def finite_fixture():
    return dict(s_m=.007, reason=None, station_pair=[6, 8], bridged=False, extended=False,
                chord_deficit_m={'8': -.00035}, aperture_supported=True)


def reference():
    return reader.Reference(np.zeros(96), np.eye(96), 1.)


def vector(x):
    out = np.zeros(96)
    out[0] = x
    return out


class ReaderTests(unittest.TestCase):
    def test_accepted_distances_include_threshold_and_do_not_mutate_original(self):
        ref = reference()
        for x in (0., .5, 1.):
            with self.subTest(distance=x):
                original = finite_fixture()
                before = pickle.dumps(original)
                with patch.object(reader.frozen, 'measure', return_value=original):
                    out = reader.measure(None, None, None, None, None, vector(x), ref)
                self.assertEqual(pickle.dumps({k: out[k] for k in original}), before)
                self.assertEqual(pickle.dumps(original), before)
                self.assertAlmostEqual(out['ood_mahalanobis'], x)
                self.assertEqual(out['ood_threshold'], 1.)
                self.assertFalse(out['ood_rejected'])
                self.assertEqual(out['s_m'], .007)
                self.assertIsNone(out['reason'])
                self.assertEqual(out['station_pair'], [6, 8])
                self.assertFalse(out['bridged'])
                self.assertFalse(out['extended'])
                self.assertEqual(out['chord_deficit_m'], {'8': -.00035})
                self.assertTrue(out['aperture_supported'])

    def test_rejection_clears_only_length_fields_and_preserves_diagnostics(self):
        ref = reference()
        distances = (math.nextafter(1., math.inf), math.nan, math.inf, -math.inf)
        for x in distances:
            with self.subTest(distance=x):
                original = finite_fixture()
                before = pickle.dumps(original)
                with patch.object(reader.frozen, 'measure', return_value=original):
                    out = reader.measure(None, None, None, None, None, vector(x), ref)
                self.assertEqual(pickle.dumps(original), before)
                self.assertTrue(out['ood_rejected'])
                if math.isfinite(x):
                    self.assertEqual(out['ood_mahalanobis'], x)
                else:
                    self.assertIsNone(out['ood_mahalanobis'])
                self.assertIsNone(out['s_m'])
                self.assertEqual(out['reason'], 'feature_ood_abstention')
                self.assertIsNone(out['station_pair'])
                self.assertIsNone(out['bridged'])
                self.assertIsNone(out['extended'])
                self.assertEqual(out['chord_deficit_m'], {'8': -.00035})
                self.assertTrue(out['aperture_supported'])
                self.assertEqual(ambiguity(out['s_m']), 'ABSTAIN')

    def test_existing_no_aperture_abstention_is_preserved_for_either_ood_outcome(self):
        ref = reference()
        for x, reject in ((.5, False), (math.nextafter(1., math.inf), True)):
            with self.subTest(distance=x):
                original = dict(s_m=None, reason='no_aperture', aperture_supported=False,
                                aperture_reason='no_aperture', chord_deficit_m={'8': -.00035})
                before = pickle.dumps(original)
                with patch.object(reader.frozen, 'measure', return_value=original):
                    out = reader.measure(None, None, None, None, None, vector(x), ref)
                self.assertEqual(pickle.dumps({k: out[k] for k in original}), before)
                self.assertEqual(pickle.dumps(original), before)
                self.assertIs(out['ood_rejected'], reject)
                self.assertIsNone(out['s_m'])
                self.assertEqual(out['reason'], 'no_aperture')
                self.assertFalse(out['aperture_supported'])
                self.assertEqual(out['aperture_reason'], 'no_aperture')
                self.assertEqual(out['chord_deficit_m'], {'8': -.00035})
                self.assertNotIn('station_pair', out)
                self.assertNotIn('bridged', out)
                self.assertNotIn('extended', out)
                self.assertEqual(ambiguity(out['s_m']), 'ABSTAIN')

    def test_capture_selects_current_feature_and_close_removes_hook(self):
        fuse = nn.Identity()
        net = SimpleNamespace(fuse=fuse)
        observer = reader.Observer(net)
        f = torch.empty(2, 96, 3, 4)
        f[0] = -100.
        f[1] = torch.arange(96, dtype=torch.float32).reshape(96, 1, 1).expand(96, 3, 4)
        out = fuse(f)
        self.assertIs(out, f)
        np.testing.assert_array_equal(observer.vector, np.arange(96, dtype=np.float64))
        observer.close()
        self.assertFalse(fuse._forward_hooks)


class SplitLockTests(unittest.TestCase):
    def test_staged_raw_split_locks_and_h1_always_locked(self):
        from run_s1b_v4_2_study import SplitLock
        stages = ('fit_ood', 'preflight', 'D_cal', 'D_val', 'seal')
        active = {'fit_ood': 'd_train', 'preflight': 'd_train', 'D_cal': 'd_cal',
                  'D_val': 'd_val', 'seal': None}
        for stage in stages:
            with self.subTest(stage=stage):
                lock = SplitLock(stage)
                if active[stage] is not None:
                    lock.active = active[stage]
                for split in ('d_train', 'd_cal', 'd_val'):
                    fake_path = Path(split) / 'ep00000.json'
                    exact = Path(os.path.abspath(os.fsdecode(fake_path)))
                    if active[stage] == split:
                        lock.reads.add(exact)
                        lock('open', (str(fake_path), 'rb', os.O_RDONLY))
                    else:
                        with self.assertRaises(PermissionError):
                            lock('open', (str(fake_path), 'rb', os.O_RDONLY))
                    for event in ('os.scandir', 'os.listdir', 'os.mkdir'):
                        with self.assertRaises(PermissionError):
                            lock(event, (str(fake_path),))
                fake_path = Path('H1_holdout') / 'never.npz'
                events = (('open', (str(fake_path), 'rb', os.O_RDONLY)),
                          ('os.scandir', (str(fake_path),)),
                          ('os.listdir', (str(fake_path),)),
                          ('os.mkdir', (str(fake_path),)))
                for event, args in events:
                    with self.assertRaises(PermissionError):
                        lock(event, args)


if __name__ == '__main__':
    unittest.main()
