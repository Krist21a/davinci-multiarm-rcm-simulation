"""Optical refusal semantics and truth isolation of both plug-in hooks."""

import unittest
from dataclasses import FrozenInstanceError, replace

from davinci_rcm.perception import BasePerception, CameraMeta, MarkerPerception, PerceptionResult, Status
from davinci_rcm.safety import GroundTruth, TruthReadInControl
from davinci_rcm.sim import OfflineBackend


class PerceptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with OfflineBackend() as backend:
            cls.obs = backend.observe()
            cls.meta = CameraMeta(backend.metres_per_pixel)

    def test_valid_fix_uses_calibration_and_immutable_axis(self):
        result = MarkerPerception().estimate(self.obs, camera_meta=self.meta)
        self.assertEqual(result.status, Status.VALID)
        self.assertEqual((result.front_m, result.tip_m, result.direction), (0., -.003, (1., 0.)))
        self.assertAlmostEqual(result.uncertainty_m, .000125)
        axis = [1., 0.]
        copy = replace(result, direction=axis)
        axis[0] = 0.
        self.assertEqual(copy.direction, (1., 0.))
        with self.assertRaises(FrozenInstanceError):
            copy.front_m = .009

    def test_inconsistent_or_missing_fixes_never_become_valid(self):
        with self.assertRaises(ValueError):
            PerceptionResult(Status.VALID, True, True)
        with self.assertRaises(ValueError):
            PerceptionResult(Status.UNKNOWN, front_m=0.)
        with self.assertRaises(ValueError):
            PerceptionResult(Status.VALID, True, True, 0., 0., (2., 0.), float("nan"))
        with self.assertRaises(ValueError):
            CameraMeta(0.)

    def test_unknown_without_calibration_depth_or_contiguous_slit(self):
        decoder = MarkerPerception()
        self.assertEqual(decoder.estimate(self.obs).status, Status.UNKNOWN)
        missing = self.obs.rgb.copy()
        missing[23] = 0
        speck = self.obs.rgb.copy()
        speck[23, 56] = [255, 0, 255]
        for obs in (replace(self.obs, rgb=missing), replace(self.obs, rgb=speck),
                    replace(self.obs, depth_m=self.obs.depth_m * 0)):
            fix = decoder.estimate(obs, camera_meta=self.meta)
            self.assertEqual(fix, PerceptionResult(Status.UNKNOWN, True, True))

    def test_occlusion_abstains_without_reusing_previous_fix(self):
        decoder = MarkerPerception()
        decoder.estimate(self.obs, camera_meta=self.meta)
        rgb = self.obs.rgb.copy()
        rgb[17] = 0
        fix = decoder.estimate(replace(self.obs, rgb=rgb), camera_meta=self.meta)
        self.assertEqual(fix, PerceptionResult(Status.OCCLUDED, True, False))

    def test_abstract_contract_and_callbacks_cannot_elevate(self):
        with self.assertRaises(TypeError):
            BasePerception()
        source = GroundTruth(lambda: {"cut_m": .009})

        class Probe(BasePerception):
            def _reset(self):
                source.read()

            def _estimate(self, obs, *, camera_meta):
                with source.purpose("scorer"):
                    return source.read()

        with source.purpose("scorer"):
            with self.assertRaises(TruthReadInControl):
                Probe().reset()
            with self.assertRaises(TruthReadInControl):
                Probe().estimate(self.obs)
            self.assertEqual(source.read()["cut_m"], .009)
