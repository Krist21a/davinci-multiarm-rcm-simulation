"""Conservatively discard jointly far or clipped rays before the two-image check."""
import math
import numpy as np

import phase4_stationary_pair as original
from phase4_stationary_pair import packets, Incompatible

PAIR = original.combine
FAR = np.float32(packets.FAR-10.*packets.SIGMA)
CHANGE = 10.*math.sqrt(2.)*packets.SIGMA


def combine(first,second):
    rgb,a,valid = packets.packet('work',first)
    other,b,mask = packets.packet('work',second)
    if not np.array_equal(rgb,other):
        raise Incompatible('color')
    # Discard only if neither view has a valid return outside the far band.
    far = (~valid | (a>FAR)) & (~mask | (b>FAR))
    mismatch = valid!=mask
    if np.any(mismatch & ~far):
        raise Incompatible('validity')
    retain = valid & mask & ~far
    x = np.where(retain,a,np.float32(0))
    y = np.where(retain,b,np.float32(0))
    if np.max(np.abs(x-y))>CHANGE:
        raise Incompatible('depth')
    pair,metrics = PAIR((rgb,x,retain),(other,y,retain))
    n = int(mismatch.sum())
    nearest = float(np.maximum(a[mismatch],b[mismatch]).min()) if n else None
    return pair,dict(metrics,removed=int(((valid | mask) & far).sum()),discrepant=n,nearest_m=nearest)
