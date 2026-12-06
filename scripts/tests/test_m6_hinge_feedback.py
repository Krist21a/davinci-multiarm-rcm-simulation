from pathlib import Path
import json
import sys
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/k) for k in ('vision', 'learn')]
import m6_hinge_feedback as feedback
from m6_hinge_view_v2 import project_disk

PLAN = json.loads((ROOT/'config/task/m6_hinge_dev_v1.json').read_bytes())


class HingeFeedback(unittest.TestCase):
    def test_rcm_headroom_limits_diagonal_pixel_correction_before_dispatch(self):
        q = np.array([5.471294615603833, .3776145898167498])
        limits = np.array([6., 6.])
        J = np.array([[18., -2.], [-2., 19.]])
        d = project_disk(J, np.array([36.51449, 0.]), q, limits, 1.25)
        self.assertTrue((abs(q+d) <= limits).all())
        self.assertLessEqual(np.linalg.norm(d), 1.25)
        self.assertGreater((J@d)[0], 1.)
        with self.assertRaises(ValueError):
            project_disk(J, np.array([36., 0.]), np.array([6.2, 0.]), limits, 1.25)

    def test_missing_or_disagreeing_stations_cannot_request_pull(self):
        ref = dict.fromkeys(range(7, 12), .009)
        for obs in ({6:.008, 7:.008, 8:.008}, {7:.008, 8:.0086, 9:.0094}, {k:.010 for k in ref}):
            with self.assertRaises(ValueError):
                feedback.deficit(ref, obs, PLAN['traction'])

    def test_proportional_closed_loop_reduces_deficit_and_respects_travel(self):
        cfg = PLAN['traction']
        ref = {j:.009+j*.00001 for j in range(7, 12)}
        obs = {j:x-.0007 for j, x in ref.items()}
        steps = []
        for _ in range(cfg['updates']):
            e = feedback.deficit(ref, obs, cfg)
            step = feedback.pull_step(e, sum(steps), cfg)
            if not step:
                break
            obs = {j:x+.6*step for j, x in obs.items()}
            steps.append(step)
        self.assertLess(abs(feedback.deficit(ref, obs, cfg)), cfg['deadband_m'])
        self.assertGreater(len(set(steps)), 1)
        self.assertLessEqual(sum(steps), cfg['travel_per_arm_m'])
        with self.assertRaises(ValueError):
            feedback.pull_step(.0005, cfg['travel_per_arm_m'], cfg)

    def test_foreground_and_frame_edge_are_different_feedback_tasks(self):
        cfg = PLAN['camera']
        anchor = np.array([90., 80.])
        obs = dict(bounds=np.array([[10., 20.], [110., 90.]]), shape=[300, 200], center=anchor,
                   marker_ok=True, depth=.12, objects=[])
        self.assertEqual(feedback.view_error(obs, anchor, cfg)[0], 'edge')
        obs['objects'] = [([5, 25], [15, 35], .03)]
        mode, desired, _, _ = feedback.view_error(obs, anchor, cfg)
        self.assertEqual(mode, 'parallax')
        self.assertLess(desired[0], 0)
        obs.update(marker_ok=False, objects=[])
        with self.assertRaises(ValueError):
            feedback.view_error(obs, anchor, cfg)

    def test_jacobian_predicts_actual_relative_parallax_not_only_pan(self):
        f = SimpleNamespace(R=np.eye(3), t=np.array([.01, .005, .06]), focal=900., depth=np.empty((960, 1280)))
        uv, pivot = np.array([730., 241.]), np.zeros(3)
        axes = np.array([[0., 1., 0.], [-1., 0., 0.]])
        def displaced(depth, q):
            pp = np.array([639.5, 479.5])
            point = f.t+np.r_[(pp-uv)*depth/f.focal, depth]
            r = Rotation.from_rotvec(axes[0]*np.deg2rad(q)).as_matrix()
            p = r.T@point-f.t
            return pp-f.focal*p[:2]/p[2]
        jac = [feedback.pixel_jacobian(f, uv, z, axes, pivot) for z in (.035, .13)]
        eps = .00001
        measured = (displaced(.035, eps)-displaced(.13, eps))/eps
        np.testing.assert_allclose((jac[0]-jac[1])[:, 0], measured, atol=.0001)

    def test_loaded_reference_is_optical_and_blackout_refuses(self):
        folder = ROOT/'validation/task/m5_v4_hinge_closed_loop_v3/nominal'
        meta = json.loads((folder/'run.json').read_bytes())['captures']['001_work']['v3_marker']
        with np.load(folder/'001_work.npz') as archive:
            f = SimpleNamespace(**{k:archive[k] for k in ('rgb','depth','far','focal')})
        obs = feedback.features(f, meta, PLAN['traction']['station_rows'])
        self.assertGreaterEqual(len(obs['spans']), 3)
        f.rgb = np.zeros_like(f.rgb)
        with self.assertRaises(ValueError):
            feedback.features(f, meta, PLAN['traction']['station_rows'])
