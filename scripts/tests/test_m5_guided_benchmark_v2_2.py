"""Synthetic guard regressions for the versioned guided benchmark."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
from cut_fsm import S
from m5_guided_controller_v2_2 import AlignmentSamples, GuidedFSMV22
from m5_guided_bank_corridor_v4 import recover_open


class GuidedV22Tests(unittest.TestCase):
    def test_two_mm_gap_requires_alignment_motion_without_opening(self):
        w = SimpleNamespace(perc_cfg={'depth_noise_m':0.},view_blocked=False,
                            align_precisely=Mock(),open_scissors=Mock())
        f = object.__new__(GuidedFSMV22)
        f.w,f.cfg,f.ticks_in_state = w,{'cut':{'length_m':.009},'budgets':{'align_ticks':10}},1
        f._progress,f.go = Mock(return_value=0.),Mock()
        g = (np.array([.002,0.,0.]),np.zeros(3),np.array([1.,0.,0.]),np.array([0.,1.,0.]),0.,True)
        w.precision_geometry = Mock(return_value=g)
        f.on_align(None)
        w.align_precisely.assert_called_once_with(g)
        w.open_scissors.assert_not_called()
        f.go.assert_not_called()

    def test_median_requires_three_consecutive_same_epoch_frames(self):
        f = AlignmentSamples()
        g = np.array([[1.,0,0],[0,0,0],[1.,0,0],[0,0,1.],[1.,0,0],[0,1.,0]])
        self.assertIsNone(f.add((1,0),1,g))
        self.assertIsNone(f.add((1,0),1,g))
        self.assertIsNone(f.add((2,0),2,g))
        self.assertIsNone(f.add((2,0),3,g))
        self.assertIsNone(f.add((2,0),5,g))
        self.assertIsNone(f.add((2,0),6,g))
        outlier = g.copy()
        outlier[0,0] += 4.
        np.testing.assert_array_equal(f.add((2,0),7,outlier)[0],g[0])
        self.assertIsNone(f.add((2,0),8,None))

    def test_first_retreat_precedes_camera_change(self):
        marker = ['work','anchor']
        f = object.__new__(GuidedFSMV22)
        f.w = SimpleNamespace()
        f._closed = Mock()
        f._entry = Mock(return_value=marker[1])
        f._camera = Mock(side_effect=ValueError('test stops at camera'))
        with self.assertRaisesRegex(ValueError,'test stops'):
            f._review(marker[0],True)
        f._entry.assert_called_once_with(marker[0])
        f._camera.assert_called_once_with(marker[1])

    def test_supported_shores_and_adversarial_chords(self):
        for kind in ('open','encoded_center','unencoded_bridge','nan','disconnected_depth',
                     'twisted_adjacent_row','off_side_shore','too_long'):
            with self.subTest(kind=kind):
                bank = np.full((24,50),-1)
                cap,face = bank.copy(),bank.copy()
                z = np.full(bank.shape,1.)
                line = np.column_stack((np.full(32,12),np.arange(7,39)))
                code = 4
                bank[10:15,6:13] = code
                bank[10:15,33:40] = 13+code
                z[12,13:33] = 1.01
                if kind=='encoded_center':
                    face[12:14,24:26] = 2*code
                    z[12:14,24:26] = 1.
                if kind in ('unencoded_bridge','disconnected_depth','twisted_adjacent_row'):
                    z[12,22] = 1.
                if kind=='twisted_adjacent_row':
                    bank[12,22] = code+1
                if kind=='nan':
                    z[12,22] = np.nan
                if kind=='off_side_shore':
                    bank[12,10] = 13+code
                if kind=='too_long':
                    bank[12,13:16] = code
                    z[12,13:16] = 1.
                row = dict(row=code,status='UNKNOWN',flank_depth_m=[1.,1.])
                proof = (*line[[0,-1]],line,1.)
                result,_ = recover_open(row,proof,bank,cap,face,z,np.isfinite(z),np.zeros(2,dtype=int),0.)
                self.assertEqual(result['status'],'OPEN' if kind=='open' else 'UNKNOWN')


if __name__=='__main__':
    unittest.main()
