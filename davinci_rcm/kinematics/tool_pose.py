"""Six-DOF tool helpers. The call site supplies the calibrated neutral frame offsets."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .rcm import number, shaft_pose, within_limits


def jaw_coordinates(yaw, opening):
    if not number(yaw) or not number(opening) or opening < 0:
        raise ValueError("Invalid jaw angles")
    return yaw + opening / 2, yaw - opening / 2


def transform(matrix):
    m = np.asarray(matrix, dtype=float)
    if m.shape == (3, 4):
        m = np.vstack((m, [0, 0, 0, 1]))
    if (m.shape != (4, 4) or not np.isfinite(m).all()
            or not np.allclose(m[3], [0, 0, 0, 1])
            or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-6)
            or np.linalg.det(m[:3, :3]) < 0):
        raise ValueError("Invalid rigid transform")
    return m


def _rz(angle):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_euler("z", angle).as_matrix()
    return out


def tool_pose_fk(config, q, shaft_to_pitch, pitch_to_yaw, yaw_to_tcp):
    """Local +Z rotations. Frame offsets include the calibrated wrist axis conventions."""
    if len(q) != 6 or not all(map(number, q)):
        raise ValueError("Expected yaw, pitch, insertion, roll, wrist pitch and wrist yaw")
    return (shaft_pose(config, q[:3]) @ _rz(q[3]) @ transform(shaft_to_pitch)
            @ _rz(q[4]) @ transform(pitch_to_yaw) @ _rz(q[5]) @ transform(yaw_to_tcp))


def solve_tool_pose(fk, seed, limits, target):
    """Bounded full SE(3) inverse. Return None if the target cannot be reached."""
    if len(seed) != 6 or not within_limits(seed, limits):
        raise ValueError("Invalid six-axis seed")
    goal = transform(target)

    def residual(q):
        pose = transform(fk(q))
        rot = Rotation.from_matrix(goal[:3, :3].T @ pose[:3, :3]).as_rotvec()
        return np.r_[pose[:3, 3] - goal[:3, 3], 0.02 * rot]

    result = least_squares(residual, seed, bounds=np.asarray(limits).T, x_scale="jac",
                           gtol=1e-12, ftol=1e-12, xtol=1e-12, max_nfev=100)
    if (not result.success or not within_limits(result.x, limits)
            or np.linalg.norm(result.fun[:3]) > 2e-4 or np.linalg.norm(result.fun[3:]) > 0.02 * 0.02):
        return None
    return tuple(map(float, result.x))
