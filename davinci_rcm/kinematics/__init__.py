"""Software RCM, EndoWrist helpers and geometry-based role checks."""

from .instruments import identify_instrument, reference_geometry, role_matches
from .rcm import ARMS, Rig, rcm_error, shaft_command, shaft_pose, within_limits
from .tool_pose import jaw_coordinates, solve_tool_pose, tool_pose_fk

__all__ = [
    "ARMS", "Rig", "rcm_error", "shaft_command", "shaft_pose", "within_limits",
    "jaw_coordinates", "solve_tool_pose", "tool_pose_fk", "identify_instrument",
    "reference_geometry", "role_matches",
]
