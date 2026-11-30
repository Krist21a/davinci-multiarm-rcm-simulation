"""Independent geometry utilities for fitting a markerless tool pose.

The bounded solver uses SciPy's ``trf`` method because SciPy's ``lm`` method
supports neither parameter bounds nor the robust ``soft_l1`` loss.  This module
only solves geometry supplied by callers; it does not acquire sensor data,
select operating thresholds, or claim a complete learned S1-C implementation.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Fit:
    rotation: np.ndarray
    translation_m: np.ndarray
    jaw_rad: float
    jacobian_rank: int
    converged: bool


def _numeric_array(name, value):
    arr = np.asarray(value)
    if arr.dtype == object or arr.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be a real numeric array')
    return arr.astype(float, copy=False)


def _scalar_value(name, value):
    arr = _numeric_array(name, value)
    if arr.ndim != 0:
        raise ValueError(f'{name} must be a scalar')
    return float(arr)


def _scalar(name, value):
    arr = _numeric_array(name, value)
    if arr.ndim != 0 or not np.isfinite(arr):
        raise ValueError(f'{name} must be a finite scalar')
    return float(arr)


def _vector(name, value, length):
    arr = _numeric_array(name, value)
    if arr.shape != (length,) or not np.isfinite(arr).all():
        raise ValueError(f'{name} must be a finite shape-({length},) array')
    return arr


def _intrinsics(intr):
    arr = _vector('intr', intr, 4)
    w, h, focal, far = arr
    if w <= 0 or h <= 0 or focal <= 0 or far <= 0:
        raise ValueError('intr width, height, focal length and far depth must be positive')
    if not float(w).is_integer() or not float(h).is_integer():
        raise ValueError('intr width and height must be integer-valued')
    return arr


def _rotation_matrix(name, value):
    arr = _numeric_array(name, value)
    if arr.shape != (3, 3) or not np.isfinite(arr).all():
        raise ValueError(f'{name} must be a finite 3x3 rotation matrix')
    if np.max(np.abs(arr.T @ arr - np.eye(3))) > 1e-6 or abs(np.linalg.det(arr) - 1.) > 1e-6:
        raise ValueError(f'{name} must be orthonormal with determinant +1 within 1e-6')
    return arr


def project(points, intr):
    points = _numeric_array('points', points)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('points must be a finite Nx3 array')
    w, h, f, _ = _intrinsics(intr)
    return np.array([w / 2 - .5, h / 2 - .5]) - f * points[:, :2] / points[:, 2, None]


def jaw_points(points_H, side, pivot_Y, angle, slope=0.):
    """Return jaw-frame points after the moving-pin jaw rotation.

    ``side`` entries in {-1, 0, +1} select the moving half; side 0 stays fixed
    in Y.  Other points are H-frame offsets from the moving pin.
    """
    points_H = _numeric_array('points_H', points_H)
    if points_H.ndim != 2 or points_H.shape[1] != 3 or not np.isfinite(points_H).all():
        raise ValueError('points_H must be a finite Nx3 array')
    side = _numeric_array('side', side)
    if side.shape != (len(points_H),) or not np.isfinite(side).all() or not np.isin(side, (-1., 0., 1.)).all():
        raise ValueError('side must be a finite length-N array with entries in {-1,0,+1}')
    pivot_Y = _vector('pivot_Y', pivot_Y, 3)
    angle = _scalar('angle', angle)
    slope = _scalar('slope', slope)
    moving = side != 0
    out = np.array(points_H, dtype=float, copy=True)
    rotation = Rotation.from_rotvec(np.stack((np.zeros(len(side)), np.zeros(len(side)), side * angle / 2), axis=1))
    out[moving] = rotation.apply(out)[moving] + pivot_Y + np.array([0., slope * angle, 0.])
    return out


def fit_features(measured_uv, points_H, side, pivot_Y, intr, initial_R, initial_t, initial_jaw, *,
                 jaw_limits, translation_radius_m, rotation_radius_rad, slope=0.):
    measured_uv = _numeric_array('measured_uv', measured_uv)
    points_H = _numeric_array('points_H', points_H)
    side = _numeric_array('side', side)
    if measured_uv.ndim != 2 or measured_uv.shape[1] != 2 or not np.isfinite(measured_uv).all():
        raise ValueError('measured_uv must be a finite Nx2 array')
    if points_H.ndim != 2 or points_H.shape[1] != 3 or not np.isfinite(points_H).all():
        raise ValueError('points_H must be a finite Nx3 array')
    if len(measured_uv) != len(points_H) or len(measured_uv) < 4:
        raise ValueError('at least four finite matched point/UV pairs are required')
    if side.shape != (len(points_H),) or not np.isfinite(side).all() or not np.isin(side, (-1., 0., 1.)).all():
        raise ValueError('side must be a finite length-N array with entries in {-1,0,+1}')
    pivot_Y = _vector('pivot_Y', pivot_Y, 3)
    intr = _intrinsics(intr)
    initial_R = _rotation_matrix('initial_R', initial_R)
    initial_t = _vector('initial_t', initial_t, 3)
    initial_jaw = _scalar('initial_jaw', initial_jaw)
    jaw_limits = _vector('jaw_limits', jaw_limits, 2)
    if not jaw_limits[0] < jaw_limits[1]:
        raise ValueError('jaw_limits must be increasing')
    translation_radius_m = _scalar('translation_radius_m', translation_radius_m)
    rotation_radius_rad = _scalar('rotation_radius_rad', rotation_radius_rad)
    if translation_radius_m <= 0 or rotation_radius_rad <= 0:
        raise ValueError('translation and rotation trust radii must be positive')
    slope = _scalar('slope', slope)

    def residual(x):
        R = Rotation.from_rotvec(x[:3]).as_matrix() @ initial_R
        xyz = jaw_points(points_H, side, pivot_Y, x[6], slope) @ R.T + initial_t + x[3:6]
        front = xyz[:, 2] > 1e-6
        uv = project(np.c_[xyz[:, :2], np.maximum(xyz[:, 2], 1e-6)], intr)
        return np.where(front[:, None], uv - measured_uv, 1e5).ravel()

    start = np.array([0., 0., 0., 0., 0., 0., np.clip(initial_jaw, *jaw_limits)])
    ext = np.array([rotation_radius_rad] * 3 + [translation_radius_m] * 3)
    fit = least_squares(residual, start, bounds=(np.r_[-ext, jaw_limits[0]], np.r_[ext, jaw_limits[1]]),
                        loss='soft_l1', method='trf', x_scale=np.r_[[.05] * 3, [.002] * 3, .1])
    x = fit.x
    return Fit(Rotation.from_rotvec(x[:3]).as_matrix() @ initial_R, initial_t + x[3:6], float(x[6]),
               int(np.linalg.matrix_rank(fit.jac)), bool(fit.success))


def fixed_depth_patch(depth, intr, uv, z):
    """Classify the archived fixed-depth 9x9 patch rule.

    ``None`` means the projected TCP is invalid or the complete finite positive
    9x9 patch is unavailable inside ``float32(far)``.  Callers must treat both
    ``None`` and ``'occluded'`` as abstention.
    """
    depth = _numeric_array('depth', depth)
    if depth.ndim != 2:
        raise ValueError('depth must be a two-dimensional array')
    intr = _intrinsics(intr)
    uv = _numeric_array('uv', uv)
    if uv.shape != (2,):
        raise ValueError('uv must be a shape-(2,) array')
    z_arr = _numeric_array('z', z)
    if z_arr.ndim != 0:
        raise ValueError('z must be a scalar')
    w, h, _, far = intr
    w, h = int(w), int(h)
    if depth.shape != (h, w):
        raise ValueError('depth shape must exactly match (intr height, intr width)')
    if not np.isfinite(uv).all() or not np.isfinite(z_arr):
        return None
    u, v = uv
    z = float(z_arr)
    if not (0 <= u < w and 0 <= v < h and 0 < z < far):
        return None
    x, y = round(u), round(v)
    if not (4 <= x < w - 4 and 4 <= y < h - 4):
        return None
    patch = depth[y - 4:y + 5, x - 4:x + 5].astype(np.float64)
    if not ((patch > 0) & (patch <= np.float32(far))).all():
        return None
    return 'occluded' if np.max(1000 * (patch[3:6, 3:6] - z)) < -3 else 'clear'


def assess_fit(fit, depth, intr, tcp_Y, silhouette_iou, *, min_iou, surface_rms_m=None):
    if not isinstance(fit, Fit):
        raise ValueError('fit must be a Fit instance')
    rotation = _rotation_matrix('fit.rotation', fit.rotation)
    translation = _vector('fit.translation_m', fit.translation_m, 3)
    _scalar('fit.jaw_rad', fit.jaw_rad)
    if not isinstance(fit.converged, (bool, np.bool_)):
        raise ValueError('fit.converged must be boolean')
    rank_arr = np.asarray(fit.jacobian_rank)
    if rank_arr.ndim != 0 or rank_arr.dtype.kind not in 'iu':
        raise ValueError('fit.jacobian_rank must be an integer scalar')
    rank = int(rank_arr)
    tcp_Y = _vector('tcp_Y', tcp_Y, 3)
    intr = _intrinsics(intr)
    silhouette_iou = _scalar_value('silhouette_iou', silhouette_iou)
    min_iou = _scalar('min_iou', min_iou)
    if not 0 <= min_iou <= 1:
        raise ValueError('min_iou must be in [0,1]')
    rms = None
    if surface_rms_m is not None:
        rms = _scalar_value('surface_rms_m', surface_rms_m)

    if not fit.converged:
        return False, 'not_converged'
    if rank != 7:
        return False, 'rank_deficient'
    if not min_iou <= silhouette_iou <= 1:
        return False, 'silhouette_iou'
    tcp = tcp_Y @ rotation.T + translation
    w, h, _, far = intr
    if not 0 < tcp[2] < far:
        return False, 'tcp_outside_view'
    uv = project(tcp[None, :], intr)[0]
    if not (0 <= uv[0] < w and 0 <= uv[1] < h):
        return False, 'tcp_outside_view'
    if depth is not None:
        if rms is None or not 0 <= rms <= .0005:
            return False, 'surface_rms'
        if fixed_depth_patch(depth, intr, uv, tcp[2]) != 'clear':
            return False, 'tcp_depth_patch'
    return True, 'ok'
