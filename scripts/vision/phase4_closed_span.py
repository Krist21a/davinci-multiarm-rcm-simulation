"""A fixed 14-row second depth strip. Ignore broken metal spans."""
import numpy as np

import phase4_closed_depth as depth
from phase4_closed_depth import contour, require


def strip(sections):
    rows = np.asarray(sections,dtype=float)
    require(rows.shape==(contour.ROWS,5) and np.isfinite(rows).all())
    extra = rows[41:55]
    left,right,y,z,n = extra.T
    require(np.all((n>0) & (right-left>=n) & (z>100.) & (z<160.)) and np.all(np.diff(y)==-1))
    full = (right-left==n)
    require(full.sum()>=10 and n[full].sum()>=400)
    return extra[full]
