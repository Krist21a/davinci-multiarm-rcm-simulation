"""A conservative working limit from the projected footprint of a camera pixel."""
from dataclasses import replace

import numpy as np


def pixel_reserve(chart, focal):
    # At fixed camera depth one pixel spans z/f metres in each image direction.
    # Project the near corner of this pixel onto the measured working axis.
    axis, point = (np.asarray(x, dtype=float) for x in (chart.direction, chart.limit))
    if (axis.shape != (3,) or point.shape != (3,) or not np.isfinite([axis, point]).all()
            or not np.isfinite(focal) or focal <= 0 or point[2] <= 0
            or abs(np.linalg.norm(axis)-1.) > 1e-6):
        raise ValueError('invalid camera chart')
    return float(.5*point[2]*np.abs(axis[:2]).sum()/focal)


def candidate(chart, focal):
    if chart is None or chart.prefix_mm < 6:
        return chart, 0.
    if chart.prefix_mm not in (6, 7, 8):
        raise ValueError('unexpected late work ordinal')
    delta = pixel_reserve(chart, focal)
    return replace(chart, limit=chart.limit-delta*chart.direction), delta
