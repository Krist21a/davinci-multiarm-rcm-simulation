"""Recover the motion of each outer point using masked image contours and local depth."""
import numpy as np

import phase4_patch_motion as fit
from phase4_outer_consensus import local,K,project,ray,require,RADII


def transfer(previous,now,xyz,radius,mode):
    """Use both original patch radii. Refit current depth and bound the round trip in two units."""
    require(mode in fit.MODES and radius in RADII)
    if xyz[2]<=0.:
        return None
    r = fit.RADII[RADII.index(radius)]
    p = project(xyz)
    a,b = [fit.patch(f,p) for f in (previous,now)]
    first = fit.estimate(a,b,1000.*xyz,r,mode)
    if first is None:
        return None
    destination = xyz+.001*np.array(first['mm'])
    q = project(destination)
    other = local.lift(now[:2],q,K)
    if other is None:
        return None
    c,d = [fit.patch(f,q) for f in (now,previous)]
    second = fit.estimate(c,d,1000.*other,r,mode)
    if second is None:
        return None
    cycle = float(np.linalg.norm(np.add(first['mm'],second['mm'])))
    returned = other+.001*np.array(second['mm'])
    err = float(np.linalg.norm(ray(xyz)-ray(returned)))
    if cycle>.12 or err>1.:
        return None
    # Only the movement of the ray is shared between the two directions.
    centre = p+.5*((q-p)-(project(returned)-q))
    point = local.lift(now[:2],centre,K)
    if point is None:
        return None
    return dict(mode=mode,radius=r,first=first,second=second,cycle_mm=cycle,cycle_px=err,xyz=point.tolist())
