"""Cross-view terminal profiles from simultaneous unmarked optical frames. No motion interface."""
import numpy as np

import phase4_bank_frontier as bank
import phase4_plain_read as stock
from phase4_plain_read import require,Unreadable
from phase4_narrow_window import FOCAL,SHAPE
from phase4_wide_window import FOCAL as WIDE

ORIGINS = ('fixed_rim','mouth_rim')
HALF = 16
DEPTH = 32


def coordinates(point,angle,xy):
    c,s = np.cos(angle),np.sin(angle)
    return (xy-point)@np.array([[c,s],[s,-c]])


def summarize(columns):
    require(len(columns)==2*HALF)
    left,right = [[x for x in h if x is not None] for h in (columns[:HALF],columns[HALF:])]
    if min(len(left),len(right))<12:
        return None
    a,b = map(np.median,(left,right))
    all_rows = np.asarray(left+right)
    return dict(tilt_px=float(b-a),spread_px=float(np.median(abs(all_rows-np.median(all_rows)))),
                offset_px=float(np.median(all_rows)),valid=len(all_rows))


def profile(rgb,z,point,angle):
    h,w = z.shape
    x0,y0 = np.rint(point).astype(int)
    require(40<=x0<w-40 and 40<=y0<h-40 and np.isfinite(angle))
    y,x = np.mgrid[y0-40:y0+41,x0-40:x0+41]
    u,d = coordinates(point,angle,np.stack((x,y),axis=2)).transpose(2,0,1)
    depth = z[y,x]
    material = (stock.face(rgb[y,x])|stock.wall(rgb[y,x]))&(depth>.10)&(depth<.17)
    far = depth>.17
    columns = []
    for i in range(-HALF,HALF):
        strip = (u>=i)&(u<i+1)&(abs(d)<=DEPTH)
        order = np.argsort(d[strip])
        solid,back,height = [v[strip][order] for v in (material,far,d)]
        # Two consecutive near samples and two consecutive valid distant samples.
        ids = np.flatnonzero(solid[:-3]&solid[1:-2]&back[2:-1]&back[3:])+1
        if len(ids)==1:
            j = ids[0]
            value = float(.5*(height[j]+height[j+1])) if height[j+1]-height[j]<=2. else None
        else:
            value = None
        columns.append(value)
    return dict(origin=point.tolist(),angle=angle,columns=columns,summary=summarize(columns))


def observe(wide,detail):
    """Only camera calibration, the current wide geometry and the current native narrow pixels."""
    rgb,z,valid = detail
    require(rgb.shape==(*SHAPE,3) and z.shape==valid.shape==SHAPE and
            z.dtype==np.float32 and rgb.dtype==np.uint8 and valid.dtype==bool and
            np.all(np.isfinite(z)) and np.array_equal(valid,z>0.))
    try:
        front = bank.locate(*wide)
        mid = (np.array(SHAPE[::-1])-1)*.5
        return {k:profile(rgb,z,mid+(np.asarray(front['rays'][k])-255.5)*(FOCAL/WIDE),front['angle'])
                for k in ORIGINS}
    except (Unreadable,np.linalg.LinAlgError):
        return None
