"""Grounded four-arm RCM, EndoWrist and neutral geometry checks."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from davinci_rcm.kinematics import (
    ARMS, Rig, identify_instrument, jaw_coordinates, rcm_error, reference_geometry, role_matches,
    shaft_command, shaft_pose, solve_tool_pose, tool_pose_fk, within_limits,
)
from davinci_rcm.paths import Assets


class KinematicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = Assets()
        cls.rig = Rig(cls.assets)

    def test_rcm_error_and_invalid_axis(self):
        self.assertAlmostEqual(rcm_error([.003, .004, 4], [0, 0, 1], [0, 0, -3]), .005)
        for axis in ([0, 0, 0], [np.nan, 0, 1], [1, 2]):
            with self.assertRaises(ValueError):
                rcm_error([0]*3, [0]*3, axis)

    def test_four_arm_homes_and_inverse(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                c = self.rig.arms[arm]
                ins = c["insertion_home"]
                home = shaft_pose(c, (0, 0, ins))
                np.testing.assert_allclose(home[:3, 3], c["shaft_home"], atol=1e-9)
                target = (1.5, -2.0, ins + .001)
                pose = shaft_pose(c, target)
                self.assertLess(rcm_error(c["rcm_world"], pose[:3, 3], pose[:3, 2]), 1e-12)
                offset = 0.0 if arm == "ecm" else .467
                tip = pose[:3, 3] + offset * pose[:3, 2]
                np.testing.assert_allclose(shaft_command(c, tip, offset), target, atol=1e-9)

    def test_complete_joint_limits_and_nonfinite(self):
        for arm in ARMS:
            for limits in (self.rig.limits(arm), [j["limits"] for j in self.rig.arms[arm]["joints"]]):
                q = [hi for _, hi in limits]
                self.assertTrue(within_limits(q, limits))
                self.assertFalse(within_limits(q[:-1], limits))
                for i in range(len(q)):
                    for invalid in (q[i] + .001, np.nan, np.inf, True):
                        self.assertFalse(within_limits(q[:i] + [invalid] + q[i+1:], limits))
        self.assertAlmostEqual(self.rig.jaw_limit("psm3"), 1.0472)

    def test_six_axis_pose_round_trip_and_refusal(self):
        c = self.rig.arms["psm2"]
        pitch, yaw, tcp = [np.eye(4) for _ in range(3)]
        pitch[:3, :3] = yaw[:3, :3] = Rotation.from_euler("xyz", [-np.pi/2, -np.pi/2, 0]).as_matrix()
        pitch[2, 3], yaw[0, 3], tcp[1, 3] = .467, .0091, .01305

        def fk(q):
            return tool_pose_fk(c, q, pitch, yaw, tcp)

        goal = fk((1.4, -.6, .024, .15, .07, -.13))
        limits = self.rig.limits("psm2")
        seed = [0, 0, .02, 0, 0, 0]
        solution = solve_tool_pose(fk, seed, limits, goal)
        self.assertIsNotNone(solution)
        np.testing.assert_allclose(fk(solution), goal, atol=1e-6)
        goal[0, 3] += 3
        self.assertIsNone(solve_tool_pose(fk, seed, limits, goal))
        np.testing.assert_allclose(jaw_coordinates(.1, .4), (.3, -.1))

    def test_real_instrument_mesh_and_role_capabilities(self):
        refs = {m: reference_geometry(self.assets, self.rig.tools[m]) for m in ("420179", "legacy_lnd")}
        observed = {part: points[::4] for part, points in refs["420179"].items()}
        identified = identify_instrument(observed, refs)
        self.assertEqual(identified, "420179")
        self.assertTrue(role_matches(self.rig, "psm2", identified))
        self.assertFalse(role_matches(self.rig, "psm1", identified))
        self.assertFalse(role_matches(self.rig, "psm2", "cutting"))
        self.assertFalse(role_matches(self.rig, "psm3", "420172"))
        self.assertFalse(role_matches(self.rig, "ecm", None))
        self.assertTrue(role_matches(self.rig, "ecm", "endoscope_camera"))
        observed["jaw_minus"] = observed["jaw_minus"] + .005
        self.assertIsNone(identify_instrument(observed, refs))

    def test_ambiguous_geometry_and_missing_capability(self):
        surface = np.array([[0, 0, 0], [0, .001, 0], [.001, 0, 0]])
        observed = dict.fromkeys(("wrist", "jaw_plus", "jaw_minus"), surface)
        self.assertIsNone(identify_instrument(observed, {"a": observed, "b": observed}))
        rig = Rig(self.assets)
        rig.tools = {**rig.tools, "420179": {"model": "420179", "capabilities": ["grasp"]}}
        self.assertFalse(role_matches(rig, "psm2", "420179"))
