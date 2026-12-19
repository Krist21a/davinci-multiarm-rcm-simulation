"""Two optical progress coordinates, neither calibrated in millimetres nor a motion permit."""
import numpy as np
from scipy import ndimage

import phase4_shaft_return as baseline
from phase4_shaft_return import eye,UNKNOWN

METHODS = ('distances','appearance')


def coordinate(home,peak,now):
    """Project the current observation onto the line between the two measured images."""
    span = home-peak
    den = np.sum(span*span)
    if not (np.isfinite(den) and den>0):
        return None
    return float(np.sum((now-peak)*span)/den)


def appearance(components):
    if len(components)!=3 or any(c is None for c in components):
        return [None,None]
    x0,y0,x1,y1 = components[0]['box']
    roi = np.s_[y0:y1,x0:x1]
    masks = [c['mask'][roi] for c in components]
    outline = coordinate(*(m.astype(float) for m in masks))
    interior = ndimage.binary_erosion(np.logical_and.reduce(masks),iterations=3)
    if interior.sum()<800:
        return [outline,None]
    observed = []
    for c in components:
        v = c['gray'][roi][interior].astype(float)
        v -= v.mean()
        energy = np.sum(v*v)
        if not (np.isfinite(energy) and energy>=1.):
            return [outline,None]
        observed.append(v/np.sqrt(energy))
    return [outline,coordinate(*observed)]


def distances(a,b):
    values = []
    for m in eye.METHODS[:-1]:
        x,y = a[m]['mm'],b[m]['mm']
        if x is None or y is None or not np.isfinite([x,y]).all() or x<=y:
            values.append(None)
        else:
            values.append(-y/(x-y))
    return values


def label(values,a,b):
    if any(x is None or not np.isfinite(x) for x in values):
        return UNKNOWN
    if all(.25<x<.75 for x in values):
        return 'partial'
    observed = (a['agreement']['state'],b['agreement']['state'])
    if all(.75<x<1.25 for x in values) and observed==('quiet','outward'):
        return 'returned'
    if all(-.25<x<.25 for x in values) and observed==('inward','quiet'):
        return 'displaced'
    return UNKNOWN


def assess(ids,pairs,components):
    n = len(ids)
    eye.require(4<=n<=5 and len(components)==n)
    original = baseline.classify(ids,pairs)
    side = original['side']
    result = dict(original=original,progress={},labels={})
    if side is None:
        result['labels'] = {k:UNKNOWN for k in METHODS}
        return result
    index = eye.SIDES.index(side)
    row = {(p['i'],p['j']):p['result'][side] for p in pairs}
    a,b = row[1,n-1],row[2,n-1]
    for name,values in (('distances',distances(a,b)),
                        ('appearance',appearance([components[i][index] for i in (1,2,n-1)]))):
        result['progress'][name] = values
        result['labels'][name] = label(values,a,b)
    return result
