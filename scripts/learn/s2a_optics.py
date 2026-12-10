"""Read-only optics and sensor-stream adapters for offline S2-A prediction.

This module performs no motion, scoring, protocol selection, or timing decision.
"""
import math

import numpy as np

import markerless_stage1_data as data
from stage1_dval_metrics_v1 import target


def _numeric(name, value):
    arr = np.asarray(value)
    if arr.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be a real numeric array')
    return arr.astype(float, copy=False)


def _vector(name, value, shape):
    arr = _numeric(name, value)
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError(f'{name} must be finite with shape {shape}')
    return arr


def _rotation(R):
    R = _vector('R', R, (3, 3))
    if (not np.allclose(R.T @ R, np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(R), 1., atol=1e-6, rtol=0)):
        raise ValueError('R must be a proper rotation')
    return R


def _translation(t):
    return _vector('t', t, (3,))


def _point(p):
    return _vector('p', p, (3,))


def _intrinsics(k):
    k = _vector('intrinsics', k, (4,))
    if k[0] <= 0 or k[1] <= 0:
        raise ValueError('intrinsics focal lengths must be positive')
    return k


def world_point(R, t, p):
    """Transform a metre point into world coordinates as R @ p + t."""
    R = _rotation(R)
    t = _translation(t)
    p = _point(p)
    return R @ p + t


def camera_point(R, t, p):
    """Transform a world metre point into camera coordinates as R.T @ (p-t)."""
    R = _rotation(R)
    t = _translation(t)
    p = _point(p)
    return R.T @ (p - t)


def project(k, p):
    """Project a camera point with the registered signed optical convention."""
    k = _intrinsics(k)
    p = _point(p)
    if p[2] <= 0:
        raise ValueError('projected point must have positive z')
    return k[2:] - k[:2] * p[:2] / p[2]


def unproject(k, uv, z):
    """Unproject a pixel and positive depth with the same optical convention."""
    k = _intrinsics(k)
    uv = _vector('uv', uv, (2,))
    z = float(_vector('z', z, ()))
    if z <= 0:
        raise ValueError('z must be positive')
    return np.r_[(k[2:] - uv) * z / k[:2], z]


def select(raw, view, stream):
    """Select exactly one view/stream without enumerating or reading other keys."""
    if view not in ('main', 'hd') or stream not in ('rgbd', 'rgb_fk'):
        raise ValueError('unknown view or stream')
    prefix = 'hd_' if view == 'hd' else ''
    out = {'rgb': raw[prefix + 'rgb'], 'intrinsics': raw[prefix + 'intrinsics']}
    if stream == 'rgbd':
        out['depth'] = raw[prefix + 'depth']
    else:
        for key in ('cam_R', 'cam_t'):
            out[key] = raw[prefix + key]
        out['sensor_fk_tcp_M'] = raw['sensor_fk_tcp_M']
        out['sensor_fk_jaw_rad'] = raw['sensor_fk_jaw_rad']
    return out


def _prepare_intrinsics(intr):
    intr = _intrinsics(intr)
    if intr[2] <= 0 or intr[3] <= 0 or not float(intr[0]).is_integer() or not float(intr[1]).is_integer():
        raise ValueError('invalid camera dimensions or far plane')
    return intr


def _image(name, image, intr):
    arr = np.asarray(image)
    if arr.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be a real numeric array')
    shape = (int(intr[1]), int(intr[0]), 3)
    if arr.shape != shape:
        raise ValueError(f'{name} must have shape {shape}')
    return arr


def _homogeneous(name, value):
    arr = _vector(name, value, (4, 4))
    _rotation(arr[:3, :3])
    if not np.allclose(arr[3], np.array([0., 0., 0., 1.]), atol=1e-6, rtol=0):
        raise ValueError(f'{name} must be a proper SE(3) transform')
    return arr


def prepare(sensor, row, stream):
    """Prepare one exact selected sensor stream for read-only offline prediction."""
    if stream not in ('rgbd', 'rgb_fk'):
        raise ValueError('unknown stream')
    expected = {'rgb', 'intrinsics', 'depth'} if stream == 'rgbd' else {
        'rgb', 'intrinsics', 'cam_R', 'cam_t', 'sensor_fk_tcp_M', 'sensor_fk_jaw_rad'}
    if set(sensor) != expected:
        raise ValueError('sensor keys do not exactly match the selected stream')
    intr = _prepare_intrinsics(_numeric('intrinsics', sensor['intrinsics']))
    rgb = _image('rgb', sensor['rgb'], intr)
    crop, k = data.native_crop(intr)
    if stream == 'rgbd':
        depth = _numeric('depth', sensor['depth'])
        if depth.shape != rgb.shape[:2]:
            raise ValueError('depth dimensions must match rgb')
        _, z, _ = data.make_stream_rgbd(rgb, depth, intr, row['sigma_m'], row['rgbd_seed'])
        kwargs = {'rgbd': (rgb, z, intr)}
        x = data.image_channels(rgb[crop], z[crop])
    else:
        cam_R = _rotation(sensor['cam_R'])
        cam_t = _translation(sensor['cam_t'])
        tcp = _homogeneous('sensor_fk_tcp_M', sensor['sensor_fk_tcp_M']).copy()
        jaw = float(_vector('sensor_fk_jaw_rad', sensor['sensor_fk_jaw_rad'], ()))
        tcp[:3, :3] = cam_R.T @ tcp[:3, :3]
        tcp[:3, 3] = cam_R.T @ (tcp[:3, 3] - cam_t)
        _rotation(tcp[:3, :3])
        kwargs = {'prior': (tcp, jaw, cam_R.T)}
        x = data.image_channels(rgb[crop], None)
    x = np.asarray(x, dtype=np.float32)
    far = float(intr[3])
    return x, k, far, kwargs


def disposition(stamp, current, pose, tissue):
    """Classify same-frame optical evidence without returning motion permission."""
    if not isinstance(stamp, tuple) or not isinstance(current, tuple) or len(stamp) != 4 or len(current) != 4:
        raise ValueError('stamps must be (episode_id, epoch, tick, view) tuples')
    if stamp != current:
        return 'stale'
    if not pose['accepted']:
        return 'pose_abstain'
    s_m = tissue['s_m']
    if not tissue['aperture_supported'] or s_m is None or not math.isfinite(s_m):
        return 'tissue_abstain'
    return 'observable'
