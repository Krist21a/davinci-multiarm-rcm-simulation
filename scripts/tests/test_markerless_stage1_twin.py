"""Offline unit tests for Stage 1A (markerless_stage1_v1 protocol, unprinted render twin,
dual-stream sensor corruptions, G0 dry-run, and strict LF line endings).
"""
import json
import math
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for sub in ('scripts/learn', 'scripts/task'):
    p = str(REPO / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import render_twin_unprinted as rtu  # noqa: E402
import verify_markerless_g0 as g0  # noqa: E402
import verify_markerless_g0_v2 as g0_v2  # noqa: E402
import markerless_stage1_capture as capture  # noqa: E402
from workspace import H, NU, NV  # noqa: E402


def _synthetic_sheet_scene(shift_x=0.0, occluder_box=False):
    """Build a synthetic 14x24 flat surface-seam sheet facing a 640x480 camera at z=0.14 m."""
    W, H_px, f, far = 640, 480, 460.0, 1.0
    intr = np.array([W, H_px, f, far], dtype=np.float64)

    xs = (np.arange(NU) - (NU - 1) * 0.5) * H + shift_x
    ys = (np.arange(NV) - (NV - 1) * 0.5) * H
    xx, yy = np.meshgrid(xs, ys)
    zz = np.full_like(xx, 0.14)
    cam_nodes = np.stack((xx, yy, zz), axis=2).reshape(-1, 3)

    edges = set()
    for j in range(NV - 1):
        for i in range(NU - 1):
            k00 = j * NU + i
            k10, k01, k11 = k00 + 1, k00 + NU, k00 + NU + 1
            for a, b in ((k00, k10), (k10, k11), (k00, k11), (k00, k01), (k01, k11)):
                edges.add((min(a, b), max(a, b)))
            if i != NU // 2 - 1:
                edges.add((min(k10, k01), max(k10, k01)))
    constraints = np.array([(a, b, 1) for a, b in sorted(edges)], dtype=np.int64)

    # Background depth = 0.30 m; inside projected sheet rectangle depth = 0.14 m.
    rgb_raw = np.full((H_px, W, 3), 25, dtype=np.uint8)
    depth_raw = np.full((H_px, W), 0.30, dtype=np.float64)

    u_min = W * 0.5 - f * xs.max() / 0.14
    u_max = W * 0.5 - f * xs.min() / 0.14
    v_min = H_px * 0.5 - f * ys.max() / 0.14
    v_max = H_px * 0.5 - f * ys.min() / 0.14
    uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H_px) + 0.5)
    in_sheet = (uu >= u_min) & (uu <= u_max) & (vv >= v_min) & (vv <= v_max)
    depth_raw[in_sheet] = 0.14
    rgb_raw[in_sheet] = np.array([219, 107, 122], dtype=np.uint8)

    if occluder_box:
        # Foreground occluder patch 5 mm closer than the sheet (z = 0.135 m).
        rgb_raw[220:260, 300:340] = np.array([42, 133, 211], dtype=np.uint8)
        depth_raw[220:260, 300:340] = 0.135

    return rgb_raw, depth_raw, intr, cam_nodes, constraints


class TestMarkerlessStage1Twin(unittest.TestCase):
    def test_protocol_registered_and_hashes_valid(self):
        proto = rtu.load_registered_protocol()
        self.assertEqual(proto['id'], 'markerless_stage1_v1')
        self.assertTrue(proto['status'].startswith('REGISTERED'))
        self.assertIn('answered_questions', proto)
        self.assertNotIn('open_questions_for_user_signoff', proto)
        for q in ('Q1_sensor_streams', 'Q2_guide_band_strata', 'Q3_storage_and_episode_budget', 'Q4_gate_thresholds'):
            self.assertIn(q, proto['answered_questions'])

    def test_split_counts_disjoint_seeds_and_exact_strata(self):
        proto = rtu.load_registered_protocol()
        plan = rtu.build_split_plan(proto)
        self.assertEqual({k: len(v) for k, v in plan.items()}, {'D_train': 320, 'D_cal': 40, 'D_val': 40, 'H1_holdout': 100})
        seen_seeds = set()
        for split, strata in plan.items():
            for g in rtu.GUIDE_STRATA:
                self.assertEqual(sum(1 for x in strata if x == g), len(strata) // 4)
            for idx in range(len(strata)):
                ep = rtu.sample_episode(split, idx, proto=proto, split_plan=plan)
                self.assertNotIn(ep['seed'], seen_seeds)
                seen_seeds.add(ep['seed'])
                self.assertEqual(ep['guide_band_m'], strata[idx])

    def test_simworld_sheet_cfg_acceptance(self):
        for g in rtu.GUIDE_STRATA:
            sheet_cfg, perc_cfg = rtu.make_simworld_sheet_and_perception_cfg(g)
            self.assertEqual(sheet_cfg['seam_mode'], 'surface')
            self.assertFalse(sheet_cfg['ruler_print'])
            self.assertFalse(sheet_cfg['indexed_print'])
            self.assertFalse(perc_cfg['markers'])
            self.assertFalse(perc_cfg['material_pattern'])
            self.assertTrue(perc_cfg['exclude_tcp_marker'])
            if g is None:
                self.assertNotIn('guide_band_m', sheet_cfg)
            else:
                self.assertAlmostEqual(sheet_cfg['guide_band_m'], g)

    def test_lagrangian_shader_translation_occlusion_and_seed_diversity(self):
        rgb0, depth0, intr, nodes0, cons = _synthetic_sheet_scene(shift_x=0.0, occluder_box=False)
        out0 = rtu.render_unprinted_twin(rgb0, depth0, intr, nodes0, cons, appearance_seed=101)
        out_alt = rtu.render_unprinted_twin(rgb0, depth0, intr, nodes0, cons, appearance_seed=202)
        # Different appearance seeds produce distinct textures on the sheet.
        on_sheet = depth0 < 0.2
        diff = np.abs(out0[on_sheet].astype(np.int16) - out_alt[on_sheet].astype(np.int16)).mean()
        self.assertGreater(diff, 3.0)

        # Translating mesh vertices by +2 pixels in u (-2 * z / f in camera x) shifts the pattern coherently.
        dx_m = -2.0 * 0.14 / intr[2]
        rgb_s, depth_s, _, nodes_s, _ = _synthetic_sheet_scene(shift_x=dx_m, occluder_box=False)
        out_s = rtu.render_unprinted_twin(rgb_s, depth_s, intr, nodes_s, cons, appearance_seed=101)
        # Compare interior sheet patch shifted by 2 px horizontally (excluding shot noise tolerance).
        p0 = out0[220:260, 290:350].astype(np.float64)
        ps_shifted = out_s[220:260, 292:352].astype(np.float64)
        ps_unshifted = out_s[220:260, 290:350].astype(np.float64)
        self.assertLess(np.mean(np.abs(p0 - ps_shifted)), 4.0)
        self.assertGreater(np.mean(np.abs(p0 - ps_unshifted)), np.mean(np.abs(p0 - ps_shifted)) * 1.5)

        # Foreground occluder patch (5 mm closer) keeps exact original RGB bytes.
        rgb_occ, depth_occ, _, _, _ = _synthetic_sheet_scene(shift_x=0.0, occluder_box=True)
        out_occ = rtu.render_unprinted_twin(rgb_occ, depth_occ, intr, nodes0, cons, appearance_seed=101)
        np.testing.assert_array_equal(out_occ[220:260, 300:340], rgb_occ[220:260, 300:340])

    def test_stream_rgbd_dropout_and_stream_rgb_fk_bounds(self):
        H_px, W = 120, 160
        intr = np.array([W, H_px, 140.0, 1.0], dtype=np.float64)
        rgb = np.full((H_px, W, 3), 120, dtype=np.uint8)
        depth = np.full((H_px, W), 0.15, dtype=np.float64)
        # Specular highlight lobe.
        rgb[20:30, 20:30] = 250
        # Sharp depth discontinuity step edge.
        depth[:, 80:] = 0.22
        # Steep grazing slope (> 70 deg) in lower-left region.
        yy, xx = np.mgrid[60:110, 10:60]
        depth[60:110, 10:60] = 0.14 + 0.008 * (xx - 10)

        _, depth_out, valid = rtu.make_stream_rgbd(rgb, depth, intr, sigma_m=0.0005, seed=77)
        self.assertEqual(depth_out.dtype, np.float32)
        self.assertFalse(valid[22:28, 22:28].any())
        self.assertTrue((depth_out[22:28, 22:28] == 0.0).all())
        self.assertFalse(valid[10:15, 79:81].any())
        self.assertFalse(valid[75:95, 25:45].any())
        self.assertTrue(valid[10:15, 40:50].all())

        # stream_rgb_fk: verify SO(3), backlash bounds, and non-identity.
        clean_M = np.eye(4, dtype=np.float64)
        clean_M[:3, 3] = np.array([0.02, -0.01, 0.14])
        clean_jaw = 0.35
        res = rtu.make_stream_rgb_fk(rgb, intr, clean_M, clean_jaw, seed=99)
        M_noisy = res['corrupted_tcp_M']
        R_noisy = M_noisy[:3, :3]
        self.assertTrue(np.allclose(R_noisy.T @ R_noisy, np.eye(3), atol=1e-10))
        self.assertAlmostEqual(float(np.linalg.det(R_noisy)), 1.0, places=10)
        self.assertFalse(np.allclose(M_noisy, clean_M))
        dp = M_noisy[:3, 3] - clean_M[:3, 3]
        self.assertLessEqual(float(np.max(np.abs(dp))), 0.0025 + 1e-12)
        cos_ang = np.clip((np.trace(R_noisy @ clean_M[:3, :3].T) - 1.0) * 0.5, -1.0, 1.0)
        ang_deg = math.degrees(math.acos(float(cos_ang)))
        self.assertLessEqual(ang_deg, 3.5 + 1e-9)
        self.assertLessEqual(abs(res['corrupted_jaw_rad'] - clean_jaw), math.radians(2.0) + 1e-12)

    def test_v2_perception_tick_counts_truth_use_and_render_failure(self):
        sim = Mock()
        sim.getVisionSensorImg.return_value = (bytes(12), (2, 2))
        sim.getVisionSensorDepth.return_value = (np.full((2, 2), .1, dtype='<f4').tobytes(), (2, 2))
        truth = Mock()
        truth.purpose.return_value = nullcontext()
        truth.nodes.return_value = np.zeros((14, 24, 3))
        w = SimpleNamespace(
            _render_twin=True,
            _hd_sensor=7,
            _appearance_seed=9,
            sim=sim,
            camera=lambda: (np.eye(3), np.zeros(3)),
            sheet_origin=None,
            endo={'camera': {'view_angle_deg': 70}},
            far=1.,
            truth=truth,
            call=Mock(return_value=[0, 1, 1]),
            twin_frames=0,
            sheet_twin_frames=0,
        )
        with patch.object(g0_v2.baseline, 'HD_RESOLUTION', (2, 2)), patch.object(g0_v2, 'render_unprinted_twin') as render:
            g0_v2._TwinTraceWorld._perception_tick(w)
            self.assertEqual((w.twin_frames, w.sheet_twin_frames), (1, 0))
            truth.purpose.assert_not_called()
            truth.nodes.assert_not_called()
            render.assert_not_called()

            w.sheet_origin = np.zeros(3)
            g0_v2._TwinTraceWorld._perception_tick(w)
            self.assertEqual((w.twin_frames, w.sheet_twin_frames), (2, 1))
            truth.purpose.assert_called_once_with('dataset_label')
            truth.nodes.assert_called_once_with()
            w.call.assert_called_once_with('tissueConstraints')
            intr = render.call_args.args[2]
            expected_f = (2/2)/math.tan(math.radians(70)/2)
            self.assertTrue(np.isfinite(intr).all())
            np.testing.assert_allclose(intr, [2, 2, expected_f, 1.])

            render.side_effect = ValueError('shade failed')
            with self.assertRaisesRegex(ValueError, 'shade failed'):
                g0_v2._TwinTraceWorld._perception_tick(w)
            self.assertEqual((w.twin_frames, w.sheet_twin_frames), (3, 1))

    def test_retractor_marker_exclusion_sets_only_expected_handles(self):
        layer = 99
        sim = Mock()
        sim.object_shape_type = 1
        sim.objectspecialproperty_renderable = 2
        sim.objintparam_visibility_layer = layer
        sim.getObjectType.return_value = 1
        sim.getObjectSpecialProperty.side_effect = [7, 5, 11, 9]
        sim.getObjectInt32Param.side_effect = [255, 0, 32, 0]
        w = SimpleNamespace(sim=sim, by={'psm1_tool_tip_visual': 10, 'psm3_tool_tip_visual': 20})

        rows = capture.CaptureWorld._exclude_retractor_markers(w)

        self.assertEqual(len(rows), 2)
        self.assertEqual(sim.setObjectInt32Param.call_args_list,
                         [call(10, layer, 0), call(20, layer, 0)])
        self.assertEqual(sim.setObjectSpecialProperty.call_args_list,
                         [call(10, 5), call(20, 9)])
        self.assertEqual([r['properties_before'] for r in rows], [7, 11])
        self.assertEqual([r['properties_after'] for r in rows], [5, 9])

    def test_retractor_marker_exclusion_refuses_wrong_type_before_setters(self):
        sim = Mock()
        sim.object_shape_type = 1
        sim.getObjectType.side_effect = [1, 3]
        w = SimpleNamespace(sim=sim, by={'psm1_tool_tip_visual': 10, 'psm3_tool_tip_visual': 20})

        with self.assertRaisesRegex(ValueError, 'URDF retractor marker shapes'):
            capture.CaptureWorld._exclude_retractor_markers(w)
        sim.setObjectInt32Param.assert_not_called()
        sim.setObjectSpecialProperty.assert_not_called()
        sim.getObjectSpecialProperty.assert_not_called()

    def test_retractor_marker_exclusion_refuses_properties_readback_mismatch(self):
        layer = 99
        sim = Mock()
        sim.object_shape_type = 1
        sim.objectspecialproperty_renderable = 2
        sim.objintparam_visibility_layer = layer
        sim.getObjectType.return_value = 1
        sim.getObjectSpecialProperty.side_effect = [7, 4]
        sim.getObjectInt32Param.side_effect = [255, 0]
        w = SimpleNamespace(sim=sim, by={'psm1_tool_tip_visual': 10, 'psm3_tool_tip_visual': 20})

        with self.assertRaisesRegex(RuntimeError, 'optics readback mismatch'):
            capture.CaptureWorld._exclude_retractor_markers(w)

    def test_v2_case_gate_rejects_each_required_measurement_change(self):
        valid = dict(
            nodes_sha256_identical=True,
            baseline_ticks=4,
            twin_ticks=4,
            baseline_state='DONE',
            twin_state='DONE',
            twin_frames=4,
            sheet_twin_frames=2,
            perception_errors=0,
        )
        self.assertTrue(g0_v2.case_passes(valid))
        invalid = {
            'baseline_ticks': 5,
            'twin_frames': 3,
            'sheet_twin_frames': 0,
            'twin_state': 'RUNNING',
            'perception_errors': 1,
            'nodes_sha256_identical': False,
        }
        for key, value in invalid.items():
            with self.subTest(key=key):
                row = dict(valid)
                row[key] = value
                self.assertFalse(g0_v2.case_passes(row))

    def test_g0_dry_run_and_strict_lf_endings(self):
        dry = g0.run_dry_check()
        self.assertTrue(dry['passed'])
        self.assertEqual(len(dry['g0_cases']), 3)
        stage1_files = [
            REPO / 'config/learn/markerless_stage1_v1.json',
            REPO / 'docs/MARKERLESS_STAGE1_DESIGN_zh.md',
            REPO / 'scripts/learn/render_twin_unprinted.py',
            REPO / 'scripts/learn/verify_markerless_g0.py',
            REPO / 'scripts/learn/verify_markerless_g0_v2.py',
            REPO / 'scripts/learn/markerless_stage1_capture.py',
            REPO / 'scripts/tests/test_markerless_stage1_twin.py',
        ]
        for path in stage1_files:
            raw = path.read_bytes()
            self.assertNotIn(b'\r', raw, f'CR/CRLF found in {path}')


if __name__ == '__main__':
    unittest.main()
