"""Synthetic tests for the read-only S2-A optics adapter."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'task'))

import s2a_optics as optics
from ground_truth import GroundTruth, TruthReadInControl


R = np.array([[.6, -.8, 0.], [.8, .6, 0.], [0., 0., 1.]])
T = np.array([.1, -.2, .3])
INTR = np.array([640., 480., 500., 1.])


def rgb(width=640, height=480):
    y, x = np.mgrid[:height, :width]
    out = np.empty((height, width, 3), dtype=np.uint8)
    out[..., 0] = (40 + x + y) % 180
    out[..., 1] = (70 + 2 * x + y) % 180
    out[..., 2] = (100 + x + 2 * y) % 180
    return out


class Trap:
    def __init__(self, values, allowed):
        self.values = values
        self.allowed = set(allowed)

    def __getitem__(self, key):
        if key not in self.allowed:
            raise AssertionError(f'forbidden read: {key}')
        return self.values[key]

    def __iter__(self):
        raise AssertionError('enumeration forbidden')

    def keys(self):
        raise AssertionError('enumeration forbidden')

    def items(self):
        raise AssertionError('enumeration forbidden')


def fk_sensor():
    cam_R = R.copy()
    cam_t = T.copy()
    tcp_R = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    tcp = np.eye(4)
    tcp[:3, :3] = tcp_R
    tcp[:3, 3] = np.array([.3, .1, .2])
    return dict(rgb=rgb(), intrinsics=INTR, cam_R=cam_R, cam_t=cam_t,
                sensor_fk_tcp_M=tcp, sensor_fk_jaw_rad=.31)


class GeometryTests(unittest.TestCase):
    def test_nontrivial_world_and_camera_transform_hardcoded_points(self):
        p = np.array([.25, -.5, .4])
        expected = np.array([.65, -.3, .7])
        np.testing.assert_allclose(optics.world_point(R, T, p), expected, atol=1e-12)
        np.testing.assert_allclose(optics.camera_point(R, T, expected), p, atol=1e-12)

    def test_projection_and_unprojection_centre_corner_and_invalid_inputs(self):
        k = np.array([100., 200., 320., 240.])
        centre = np.array([.001, -.002, .1])
        corner = np.array([-.003, .004, .2])
        np.testing.assert_allclose(optics.project(k, centre), [319., 244.], atol=1e-12)
        np.testing.assert_allclose(optics.project(k, corner), [321.5, 236.], atol=1e-12)
        np.testing.assert_allclose(optics.unproject(k, [319., 244.], .1), centre, atol=1e-12)
        np.testing.assert_allclose(optics.unproject(k, [321.5, 236.], .2), corner, atol=1e-12)
        reflection = np.diag([1., 1., -1.])
        with self.assertRaises(ValueError):
            optics.world_point(reflection, T, centre)
        with self.assertRaises(ValueError):
            optics.camera_point(reflection, T, centre)
        with self.assertRaises(ValueError):
            optics.world_point(R, T, np.array([0., np.nan, 0.]))
        with self.assertRaises(ValueError):
            optics.project(k, np.array([0., 0., 0.]))
        with self.assertRaises(ValueError):
            optics.project(k, np.array([0., 0., -.1]))
        with self.assertRaises(ValueError):
            optics.unproject(k, [320., 240.], 0.)
        with self.assertRaises(ValueError):
            optics.unproject(np.array([0., 200., 320., 240.]), [320., 240.], .1)


class SensorTests(unittest.TestCase):
    def test_select_exact_keys_through_trap_without_enumeration(self):
        values = dict(hd_rgb=rgb(), hd_intrinsics=INTR, hd_depth=np.full((480, 640), .2),
                      hd_cam_R=R, hd_cam_t=T, sensor_fk_tcp_M=np.eye(4), sensor_fk_jaw_rad=.2,
                      label_tcp_M=np.eye(4), label_nodes=np.zeros((2, 2, 3)))
        allowed = ('hd_rgb', 'hd_intrinsics', 'hd_cam_R', 'hd_cam_t',
                   'sensor_fk_tcp_M', 'sensor_fk_jaw_rad')
        selected = optics.select(Trap(values, allowed), 'hd', 'rgb_fk')
        self.assertEqual(set(selected), {'rgb', 'intrinsics', 'cam_R', 'cam_t',
                                         'sensor_fk_tcp_M', 'sensor_fk_jaw_rad'})
        values = dict(hd_rgb=rgb(), hd_intrinsics=INTR, hd_depth=np.full((480, 640), .2),
                      label_tcp_M=np.eye(4))
        selected = optics.select(Trap(values, ('hd_rgb', 'hd_intrinsics', 'hd_depth')), 'hd', 'rgbd')
        self.assertEqual(set(selected), {'rgb', 'intrinsics', 'depth'})

    def test_rgbd_prepare_uses_depth_not_fk(self):
        depth = np.full((480, 640), .2)
        sensor = dict(rgb=rgb(), intrinsics=INTR, depth=depth)
        row = dict(sigma_m=0., rgbd_seed=17)
        x, k, far, kwargs = optics.prepare(sensor, row, 'rgbd')
        self.assertEqual(x.shape, (4, 384, 384))
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(set(kwargs), {'rgbd'})
        np.testing.assert_allclose(x[3], .8, atol=1e-6)
        self.assertGreater(np.count_nonzero(x[3]), 100000)
        np.testing.assert_array_equal(kwargs['rgbd'][0], sensor['rgb'])
        np.testing.assert_allclose(kwargs['rgbd'][1], .2, atol=1e-7)
        self.assertEqual(far, 1.)
        np.testing.assert_allclose(k, [500., 500., 191.5, 191.5], atol=1e-6)

    def test_rgb_fk_zero_depth_channel_and_prior_transformed_toward_camera(self):
        sensor = fk_sensor()
        original = sensor['sensor_fk_tcp_M'].copy()
        x, k, far, kwargs = optics.prepare(sensor, {}, 'rgb_fk')
        self.assertEqual(set(kwargs), {'prior'})
        tcp, jaw, camera_rotation = kwargs['prior']
        expected_R = R.T @ original[:3, :3]
        expected_t = R.T @ (original[:3, 3] - T)
        np.testing.assert_allclose(tcp[:3, :3], expected_R, atol=1e-12)
        np.testing.assert_allclose(tcp[:3, 3], expected_t, atol=1e-12)
        np.testing.assert_array_equal(sensor['sensor_fk_tcp_M'], original)
        self.assertEqual(jaw, .31)
        np.testing.assert_array_equal(camera_rotation, R.T)
        self.assertEqual(np.count_nonzero(x[3]), 0)
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(far, 1.)

    def test_prepare_refuses_extra_truth_keys(self):
        sensor = dict(fk_sensor(), label_tcp_M=np.eye(4))
        with self.assertRaises(ValueError):
            optics.prepare(sensor, {}, 'rgb_fk')
        sensor = dict(rgb=rgb(), intrinsics=INTR, depth=np.full((480, 640), .2), label_nodes=np.zeros((2, 2, 3)))
        with self.assertRaises(ValueError):
            optics.prepare(sensor, dict(sigma_m=0., rgbd_seed=0), 'rgbd')


class DispositionTests(unittest.TestCase):
    def test_every_stamp_component_mismatch_is_stale(self):
        stamp = ('ep000', 2, 7, 'main')
        pose = dict(accepted=True)
        tissue = dict(aperture_supported=True, s_m=.007)
        self.assertEqual(optics.disposition(stamp, stamp, pose, tissue), 'observable')
        for index in range(4):
            current = list(stamp)
            current[index] = 'different' if index in (0, 3) else current[index] + 1
            with self.subTest(component=index):
                self.assertEqual(optics.disposition(stamp, tuple(current), pose, tissue), 'stale')

    def test_same_frame_pose_and_tissue_vetoes_are_not_rescued(self):
        stamp = ('ep000', 2, 7, 'main')
        tissue = dict(aperture_supported=True, s_m=.007)
        self.assertEqual(optics.disposition(stamp, stamp, dict(accepted=False), tissue), 'pose_abstain')
        pose = dict(accepted=True)
        for bad in (dict(aperture_supported=False, s_m=.007),
                    dict(aperture_supported=True, s_m=None),
                    dict(aperture_supported=True, s_m=np.nan)):
            with self.subTest(tissue=bad):
                self.assertEqual(optics.disposition(stamp, stamp, pose, bad), 'tissue_abstain')


class TruthBoundaryTests(unittest.TestCase):
    def test_strict_truth_nodes_and_tcp_raise_before_world_call(self):
        truth = GroundTruth(None)
        truth.strict = True
        with self.assertRaises(TruthReadInControl):
            truth.nodes()
        with self.assertRaises(TruthReadInControl):
            truth.tcp('psm2')


if __name__ == '__main__':
    unittest.main()
