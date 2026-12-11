"""Synthetic optical checks only, independent of registered work exposures."""
from dataclasses import fields
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts/vision"))
import phase31_view_v1 as view


class OpticalScreenTests(unittest.TestCase):
    def setUp(self):
        self.rig = dict(axis_home=[0, 0, 1], transverse_x=[1, 0, 0], transverse_y=[0, 1, 0],
                        rcm_world=[0, 0, -.17], limits=dict(yaw_deg=6, pitch_deg=6, insertion_min=.07, insertion_max=.09))
        def frame():
            return SimpleNamespace(depth=np.full((256, 256), .18), focal=220., far=.3, t=np.zeros(3), R=np.eye(3))
        self.ref, self.cur = frame(), frame()
        self.cur.depth[126:131, 128:133] = .04
        self.m0 = dict(valid=True, distal_uv=[130, 128], proximal_uv=[137, 126], third_uv=[135, 132])
        self.m = dict(valid=False, distal_uv=None, proximal_uv=None, third_uv=None)
        self.args = dict(ref=self.ref, mk0=self.m0, q0=np.zeros(6), cur=self.cur, mk=self.m, q=np.zeros(6),
                         obs=dict(bank_bounds=[[115, 150], [128, 158]], center=[122, 154], depth=.18),
                         ecm=np.array([0, 0, .08]), rig=self.rig, remaining=3, closed=True)

    def test_positive_requires_new_exposure_not_a_permit(self):
        p = view.packet(**self.args)
        plan = view.propose(p)
        self.assertTrue(plan["passed"])
        self.assertGreaterEqual(plan["path_slacks_px"][-1], 3.)
        self.assertLessEqual(len(plan["path_ids"]), 2)
        self.assertEqual(list(view.decode(plan["proposal_id"])), plan["first_delta_deg"])
        self.assertNotIn("permit", plan)
        with self.assertRaises(ValueError):
            p.markers.setflags(write=True)

    def test_no_camera_search_on_blackout_or_missing_depth_reference(self):
        self.cur.depth[:] = 0
        with self.assertRaises(view.Refusal):
            view.packet(**self.args)
        self.ref.depth[:] = np.nan
        with self.assertRaisesRegex(view.Refusal, "reference"):
            view.packet(**self.args)

    def test_no_directed_foreground_and_sensor_edge(self):
        self.cur.depth[:] = .18
        with self.assertRaisesRegex(view.Refusal, "directed"):
            view.packet(**self.args)
        self.cur.depth[126:131, :133] = .04
        with self.assertRaisesRegex(view.Refusal, "sensor-edge"):
            view.packet(**self.args)

    def test_motion_budget_and_closed_guard(self):
        for change in (dict(closed=False), dict(remaining=0), dict(remaining=4), dict(q=np.ones(6))):
            with self.subTest(change=change), self.assertRaises(view.Refusal):
                view.packet(**(self.args | change))

    def test_reject_forged_inputs_and_ids(self):
        for bad in (-1, 16, False, 2.5, [1., 0.]):
            with self.assertRaises(view.Refusal):
                view.decode(bad)
        with self.assertRaises(view.Refusal):
            view.propose(SimpleNamespace(port=True))
        self.assertEqual({f.name for f in fields(view.OpticalPacket)}, {
            "markers", "bank", "contours", "R", "t", "pivot", "home", "x", "y", "q", "limits", "wh", "focal",
            "remaining"})


if __name__ == "__main__":
    unittest.main()
