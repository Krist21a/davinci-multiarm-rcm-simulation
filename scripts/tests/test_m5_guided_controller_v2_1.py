"""Regression coverage for integrated M5 guard boundaries."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
from cut_fsm import S
from m5_guided_controller_v2_1 import GuidedFSMV21, review_action
from tool_pose_active_set import bounded_step


class GuidedV21Tests(unittest.TestCase):
    def test_active_set_uses_free_joint_instead_of_clipping_yaw(self):
        j = np.array([[1.,0.,0.,0.,.01,0.]])
        e = np.array([.001])
        z = np.zeros(6)
        lo,hi = -np.ones(6),np.ones(6)
        lo[0] = 0.
        step = bounded_step(j,e,z,lo,hi)
        self.assertAlmostEqual(step[0],0.)
        self.assertLess(np.linalg.norm(j@step+e),.00002)
        self.assertTrue((step>=lo).all() and (step<=hi).all())

    def test_review_needs_increase_and_exact_target(self):
        for verdict,n,prev in (('UNKNOWN',None,7),('BELOW',7,7),('TARGET',9,9),('TARGET',9,None),
                               ('BELOW',5,6),('TARGET',True,7)):
            self.assertEqual(review_action(verdict,n,prev,.009,.002),('stop',None))
        self.assertEqual(review_action('TARGET',9,8,.010,.002),('stop',None))
        self.assertEqual(review_action('TARGET',10,8,.010,.002),('withdraw',None))
        self.assertEqual(review_action('TARGET',9,7,.009,.002),('withdraw',None))
        self.assertAlmostEqual(review_action('BELOW',8,7,.009,.002)[1],.001)
        self.assertEqual(review_action('BELOW',5,None,.009,.002),('resume',.002))

    def test_camera_exhaustion_does_not_charge_a_fourth_attempt(self):
        w = SimpleNamespace(adjust_camera=Mock())
        f = object.__new__(GuidedFSMV21)
        f.w,f.cfg,f.attempts = w,{'budgets':{'camera_adjust_attempts':3}},{S.CAMERA_ADJUST:3}
        f.visible,f.go = Mock(return_value=False),Mock()
        f.on_camera_adjust(None)
        self.assertEqual(f.attempts[S.CAMERA_ADJUST],3)
        self.assertEqual(f.go.call_args.args[0],S.FAILED)
        w.adjust_camera.assert_not_called()

    def test_refused_alignment_never_opens_closed_jaws(self):
        w = SimpleNamespace(align_scissors=Mock(return_value=None),open_scissors=Mock(),view_blocked=False)
        f = object.__new__(GuidedFSMV21)
        f.w,f.cfg = w,{'cut':{'length_m':.009},'budgets':{'align_ticks':10}}
        f.target,f.ticks_in_state = SimpleNamespace(cut_start=None),10
        f._progress,f._aligned,f.go = Mock(return_value=.006),Mock(return_value=False),Mock()
        f.on_align(None)
        w.align_scissors.assert_called_once()
        w.open_scissors.assert_not_called()
        self.assertEqual(f.go.call_args.args[0],S.FAILED)

    def test_blind_wide_view_allows_review_but_not_resume(self):
        for verdict,n,phases,outcome in (('TARGET',9,['clear'],'withdraw'),('BELOW',8,['clear','resume'],'reject')):
            with self.subTest(verdict=verdict):
                w = SimpleNamespace(trail=['anchor','before','after'],trail_valid=True,resume_index=1,
                                    at_waypoint=lambda p:True,camera=lambda:(np.eye(3),np.zeros(3)),tick=5,
                                    awaiting_new_slit=True,jaws_closed=lambda:True,perc_cfg={'depth_noise_m':0.},
                                    args=SimpleNamespace(evidence_out=Path('.'),review_advance_cap_m=.002),
                                    withdrawal_tick=None,event_log=[])
                def exposes(obs):
                    w.event_log.append(dict(event='guided_prefix_review',tick=w.tick,physically_closed=True,
                                            file='cert.npz',frame_sha256='digest',noise_sigma_m=0.))
                w.read_review = exposes
                f = object.__new__(GuidedFSMV21)
                f.w,f.cfg,f.previous_prefix = w,{'cut':{'length_m':.009}},7
                f._closed,f._camera,f._path,f._complete = Mock(),Mock(),Mock(),Mock()
                with patch('m5_guided_controller_v2_1.sha256',return_value='digest'), patch(
                        'm5_guided_controller_v2_1.measured_review',return_value=dict(verdict=verdict,prefix_mm=n)):
                    if outcome=='reject':
                        with self.assertRaisesRegex(ValueError,'fresh direct wide'):
                            f._review(None,False)
                        f._complete.assert_not_called()
                        self.assertIsNone(w.withdrawal_tick)
                    else:
                        f._review(None,False)
                        f._complete.assert_called_once()
                        self.assertEqual(w.withdrawal_tick,w.tick)
                self.assertEqual([call.args[2] for call in f._path.call_args_list],phases)


if __name__=='__main__':
    unittest.main()
