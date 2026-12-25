"""Experimental perspective check for the nominal, pink 1 mm coupon.

Use the nominal guide only to choose pixels. Never infer a gap from a missing
return. Depth must see past the flanking surfaces, with no break in the prefix.
"""

from dataclasses import dataclass
from math import acos, cos, sin

import numpy as np

from .base import BasePerception, PerceptionResult, Status


@dataclass(frozen=True, slots=True)
class GuideView:
    """Home calibration transported by encoders and accepted commands only."""

    camera: np.ndarray
    tcp: np.ndarray
    origin: np.ndarray
    along: np.ndarray
    across: np.ndarray
    focal_px: float
    far_m: float


class PerspectiveCoupon(BasePerception):
    """Conservative optical estimate in the rectified work-plane coordinates."""

    def _estimate(self, obs, *, camera_meta):
        view = camera_meta
        unknown = PerceptionResult(Status.UNKNOWN)
        if type(view) is not GuideView:
            return unknown
        h, w = obs.depth_m.shape
        tip = view.tcp[:3, 3]
        # Sample both flanks and the centre of each 1 mm band.
        offsets = np.array([-.0015, 0., .0015])
        centres = view.origin + (.0005 + .001 * np.arange(13)[:, None]) * view.along
        strip = centres[:, None, :] + offsets[None, :, None] * view.across
        points = np.vstack((tip, strip.reshape(-1, 3)))
        local = (points - view.camera[:3, 3]) @ view.camera[:3, :3]
        if not np.isfinite(local).all() or np.any(local[:, 2] <= 0):
            return PerceptionResult(Status.OCCLUDED)
        uv = [w / 2, h / 2] - view.focal_px * local[:, :2] / local[:, 2:]
        if (not np.isfinite(uv).all() or np.any(uv < 3) or np.any(uv >= [w-3, h-3])):
            return PerceptionResult(Status.OCCLUDED)
        pixels = np.rint(uv).astype(int)
        if len(np.unique(pixels[1:], axis=0)) != 39:
            return unknown
        r, g, b = obs.rgb.astype(np.int16).transpose(2, 0, 1)
        pink = (b > g + 5) & (r > b + 30)
        x, y = pixels[0]
        window = np.s_[y-2:y+3, x-2:x+3]
        tool = bool(np.any(~pink[window] & (obs.depth_m[window] > 0)
                           & (np.abs(obs.depth_m[window] - local[0, 2]) <= .0015)))
        x, y = pixels[1:].T
        surface = pink[y, x].reshape(-1, 3)
        z = obs.depth_m[y, x].reshape(-1, 3)
        delta = z - local[1:, 2].reshape(-1, 3)
        near = surface & (np.abs(delta) <= .0015)
        sides = near[:, [0, 2]]
        seen = bool(sides.all())
        if not (tool and seen):
            return PerceptionResult(Status.OCCLUDED, seen, tool)
        abstain = PerceptionResult(Status.UNKNOWN, True, True)
        if (z <= 0).any() or (z >= .999 * view.far_m).any():
            return abstain
        gap = ~surface[:, 1] & (delta[:, 1] > delta[:, [0, 2]].mean(axis=1) + .0005)
        count = int(gap.sum())
        if not gap[:count].all() or not near[count:, 1].all():
            return abstain
        offset = tip - view.origin
        along = float(offset @ view.along)
        if np.linalg.norm(offset - along * view.along) > .0015:
            return abstain
        angle = acos(float(np.clip(view.tcp[:3, 2] @ view.along, -1., 1.)))
        return PerceptionResult(Status.VALID, True, True, count * .001, along,
                                (cos(angle), sin(angle)), .0005)
