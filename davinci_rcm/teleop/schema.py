"""Versioned numeric episode contract. No pickled arrays or object dtypes."""

from dataclasses import dataclass
from math import isfinite, radians, tan

import numpy as np

SCHEMA = "davinci.teleop.v1"
SOURCE = "teleop_simulation"
AUTONOMOUS = "autonomous_simulation"
BOUNDARY = ("Non-anatomical PBD coupon. Model strain is not measured tissue force. "
            "M3 anatomical localization blocked. No clinical safety claim.")
ARMS = ("psm1", "psm2", "psm3", "ecm")
GOALS = ("off", "grip", "auto", "release")
ACTION_NAMES = tuple(
    f"{arm}_{field}" for arm in ARMS[:3]
    for field in ("dx_m", "dy_m", "dz_m", "droll_rad", "dpitch_rad", "dyaw_rad", "djaw_rad")
) + ("ecm_dyaw_deg", "ecm_dpitch_deg", "psm3_goal")
ACTION_CONVENTION = ("Requested world-frame TCP translation, logical wrist and total jaw opening "
                     "increments, ECM shaft increments and PSM3 goal id. Pre-action sensors, "
                     "post-step eval. Per-arm commit mask in psm1/psm2/psm3/ecm order.")


def camera_info(width, height, *, fov_deg=None, metres_per_pixel=None):
    if any(type(x) is not int or x <= 0 for x in (width, height)):
        raise ValueError("Invalid image size")
    info = dict(width=width, height=height, cx=width / 2, cy=height / 2, fov_deg=fov_deg)
    if fov_deg is not None:
        if not 0 < fov_deg < 180 or metres_per_pixel is not None:
            raise ValueError("Invalid perspective camera")
        focal = .5 * max(width, height) / tan(radians(fov_deg) / 2)
        info.update(projection="perspective", fx=focal, fy=focal)
    elif metres_per_pixel and isfinite(metres_per_pixel) and metres_per_pixel > 0:
        info.update(projection="orthographic", metres_per_pixel=metres_per_pixel)
    else:
        raise ValueError("Camera calibration required")
    return info


@dataclass(frozen=True, slots=True)
class Evaluation:
    cut_mm: float
    strain: float
    torn: int
    verified_done: bool = False

    def __post_init__(self):
        if (not isfinite(self.cut_mm) or self.cut_mm < 0 or not isfinite(self.strain)
                or type(self.torn) is not int or self.torn < 0 or type(self.verified_done) is not bool):
            raise ValueError("Invalid independent evaluation")


def layout(camera, encoder_names, depth):
    h, w = camera["height"], camera["width"]
    fields = {
        "obs_rgb": ("u1", (h, w, 3)),
        "obs_qpos": ("<f8", (len(encoder_names),)),
        "action": ("<f8", (len(ACTION_NAMES),)),
        "action_applied": ("?", (len(ARMS),)),
        "timestamps_s": ("<f8", ()),
        "segment_start": ("?", ()),
        "safety_vetoed": ("?", ()),
        "safety_codes": ("<U64", ()),
        "eval_cut_mm": ("<f8", ()),
        "eval_strain": ("<f8", ()),
        "eval_torn": ("<i8", ()),
        "eval_verified_done": ("?", ()),
    }
    if depth:
        fields["obs_depth_m"] = ("<f4", (h, w))
    return {k: (np.dtype(dt), shape) for k, (dt, shape) in fields.items()}
