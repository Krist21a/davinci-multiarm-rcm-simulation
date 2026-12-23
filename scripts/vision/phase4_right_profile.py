"""Track the signed movement of a visible right instrument by two long edges.
Only raw wide RGB-D at a fixed park and optical calibration enter the reader.
"""
import numpy as np

import phase4_shaft_motion as shaft
from phase4_shaft_motion import require

BANDS = ((64,144),(144,224))
WIDTH = 80


def profile(pixels):
    item = shaft.components(pixels)[1]
    if item is None:
        return None
    mask = item['mask']
    first = item['box'][0]+12
    # Compare contours on identical rays, never chase the new endpoint.
    top = mask.argmax(axis=0)
    bottom = len(mask)-1-mask[::-1].argmax(axis=0)
    height = bottom-top+1
    valid = (height>=32)&(height<len(mask)//2)&(mask.sum(axis=0)>=.9*height)
    return first,np.stack((top,bottom)),valid


def shifts(ref,now):
    if ref is None or now is None:
        return None
    first,a,av = ref
    start,b,bv = now
    if abs(first-start)>24 or first+BANDS[-1][1]>a.shape[1]:
        return None
    values = []
    for lo,hi in BANDS:
        x = np.arange(first+lo,first+hi)
        x = x[av[x]&bv[x]]
        if len(x)<.9*WIDTH:
            return None
        delta = a[:,x]-b[:,x]
        # A changed silhouette or clipping on either boundary invalidates the reading.
        if np.max(abs(delta))>24 or np.max(np.ptp(delta,axis=1))>4:
            return None
        values.extend(map(float,delta.mean(axis=1)))
    return values


def calibrate(samples):
    x = np.asarray(samples,float)
    require(x.shape==(4,4) and np.isfinite(x).all() and (x>1.).all())
    return (1.5/np.median(x,axis=0)).tolist()


def estimate(offsets,gains):
    g = np.asarray(gains,float)
    require(g.shape==(4,) and np.isfinite(g).all() and (g>0.).all())
    if offsets is None:
        return dict(mm=None,spread=None,parts=None,authority=False)
    d = np.asarray(offsets,float)
    require(d.shape==(4,) and np.isfinite(d).all() and (abs(d)<=24.).all())
    estimates = g*d
    spread = float(np.ptp(estimates))
    mm = float(estimates.mean()) if spread<=.05 else None
    return dict(mm=mm,spread=spread,parts=estimates.tolist(),authority=False)
