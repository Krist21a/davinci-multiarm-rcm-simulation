"""Scorer-side bilateral contact measurements in a jaw-local TCP frame."""

from dataclasses import dataclass
from math import hypot

from ..kinematics.rcm import number


@dataclass(frozen=True, slots=True)
class ContactReport:
    points: int
    deepest_compression_m: float
    max_slip_m: float
    lost_points: int
    slipped: bool


def _contacts(rows, thickness):
    found = {}
    for row in rows:
        i = row["node"]
        x, y, z = row["local_xyz"]
        lo, hi = row["lower"], row["upper"]
        if (type(i) is not int or i < 0 or i in found or not all(map(number, (lo, hi, x, y, z)))
                or not lo < y < hi or max(y - lo, hi - y) >= thickness / 2 - 1e-10):
            raise ValueError("Invalid or unilateral contact")
        found[i] = x, z, thickness - (hi - lo)
    return found


def contact_report(rows, thickness_m, *, previous=(), slip_threshold_m):
    """Track material IDs along TCP XZ. Losing a contact is reported separately from slip."""
    if not number(thickness_m) or thickness_m <= 0 or not number(slip_threshold_m) or slip_threshold_m < 0:
        raise ValueError("Invalid contact parameters")
    before, now = _contacts(previous, thickness_m), _contacts(rows, thickness_m)
    slip = max((hypot(now[i][0] - before[i][0], now[i][1] - before[i][1])
                for i in now.keys() & before.keys()), default=0.0)
    return ContactReport(len(now), max((p[2] for p in now.values()), default=0.0),
                         slip, len(before.keys() - now.keys()), slip > slip_threshold_m)
