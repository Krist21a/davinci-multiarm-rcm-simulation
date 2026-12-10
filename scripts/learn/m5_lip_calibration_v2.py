"""Trajectory-level split calibration for offline localisation, not a stop gate."""
import math

import numpy as np


def calibrate(predicted, points, visible, episodes, coverage):
    if (predicted.shape != points.shape or points.shape != (len(episodes), 2, 2)
            or visible.shape != points.shape[:2] or visible.dtype != np.bool_
            or episodes.ndim != 1 or not 0 < coverage < 1
            or not np.isfinite(predicted[visible]).all() or not np.isfinite(points[visible]).all()):
        raise ValueError('invalid localisation calibration inputs')
    residuals = np.linalg.norm(predicted[visible]-points[visible], axis=1)
    owners = np.broadcast_to(episodes[:, None], visible.shape)[visible]
    scores = sorted(float(np.max(residuals[owners == name])) for name in np.unique(owners))
    n = len(scores)
    k = math.ceil((n+1)*coverage)
    return dict(calibration_episodes=n, rank=k, coverage=coverage,
                radius_px=scores[k-1] if 1 <= k < n else None,
                calibrated=1 <= k < n, can_authorize_motion=False)
