"""Reference decoder for the synthetic, rectified RGB-D marker fixture."""

from dataclasses import dataclass

import numpy as np

from ..kinematics.rcm import number
from .base import BasePerception, PerceptionResult, Status


@dataclass(frozen=True, slots=True)
class CameraMeta:
    metres_per_pixel: float

    def __post_init__(self):
        if not number(self.metres_per_pixel) or self.metres_per_pixel <= 0:
            raise ValueError("Invalid orthographic calibration")


class MarkerPerception(BasePerception):
    """Two guide fiducials, a cutter marker and an unbroken coloured slit trace."""

    def _estimate(self, obs, *, camera_meta):
        if type(camera_meta) is not CameraMeta:
            return PerceptionResult(Status.UNKNOWN)
        r, g, b = obs.rgb.transpose(2, 0, 1) > 200
        start, end, tip = (~r & g & b), (r & g & ~b), (~r & ~g & b)
        slit = r & ~g & b
        tissue, tool = bool(start.any() and end.any()), bool(tip.any())
        if not tissue or not tool:
            return PerceptionResult(Status.OCCLUDED, tissue, tool)
        unknown = PerceptionResult(Status.UNKNOWN, True, True)
        if (any(mask.sum() != 1 for mask in (start, end, tip)) or not slit.any()
                or np.any(obs.depth_m[start | end | tip | slit] <= 0)):
            return unknown
        origin, goal, blade = (np.argwhere(mask)[0][::-1] for mask in (start, end, tip))
        axis = goal - origin
        length = np.linalg.norm(axis)
        direction = axis / length
        pixels = np.argwhere(slit)[:, ::-1] - origin
        # A disconnected bright speck must never count as a new front.
        if (not np.array_equal(np.sort(pixels[:, 0]), np.arange(len(pixels)))
                or np.any(pixels[:, 1] != 3) or (blade - origin)[1] != -3):
            return unknown
        size = camera_meta.metres_per_pixel
        return PerceptionResult(Status.VALID, True, True, float((len(pixels) - 1) * size),
                                float((blade[0] - origin[0]) * size),
                                tuple(map(float, direction)), size / 2)
