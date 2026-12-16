"""Find the visible mouth of a short recess before taking the native bilateral measurement."""
from contextlib import contextmanager
import math
from pathlib import Path
import sys
from types import FunctionType
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_wide_curve as prior
from phase4_wide_curve import (SHAPE,CROP,CENTRE,bridge,empty,require,Unreadable,face,wall)


def mouth(u,d,material):
    """Locate both banks at one observed depth in the image, without interpolating rays."""
    require(u.shape==d.shape==material.shape and material.dtype==bool)
    occupied = material&(d>=0.)&(d<43.)
    # The near rim faces camera and can occlude the skin. Count each rim as stock.
    heights = []
    for offset in (-1.,0.,1.):
        sample = occupied&(abs(u-CENTRE-offset)<.5)
        require(sample.any())
        heights.append(float(d[sample].max()))
    front = float(np.median(heights))
    require(7.<front<40.)
    # Take the same physical-width strip as the existing reader on continuous material.
    if front>=25.:
        return CENTRE,False
    cross = occupied&(d>=front+1.)&(d<front+4.)&(abs(u-CENTRE)<17.)
    boundaries = []
    for sign in (-1.,1.):
        side = sign*(u[cross]-CENTRE)
        positive = side[side>=0.]
        require(len(positive)>=3)
        boundaries.append(CENTRE+sign*float(positive.min()))
    left,right = boundaries
    mid = (left+right)*.5
    require(4.<=right-left<=24. and abs(mid-CENTRE)<=2.)
    return mid,True


def locate(inputs):
    rgb,z,valid = inputs
    require(rgb.shape==(*SHAPE,3) and rgb.dtype==np.uint8 and valid.dtype==bool
            and z.shape==valid.shape==SHAPE and z.dtype==np.float32)
    x0,y0,a,_ = prior.fixed_edge(face(rgb[CROP]),z)
    c,s = math.cos(a),math.sin(a)
    x1,y1 = int(x0)-48,int(y0)-55
    require(x1>=384 and y1>=224 and x1+96<=896 and y1+96<=736)
    y,x = np.mgrid[y1:y1+96,x1:x1+96]
    colors = rgb[y1:y1+96,x1:x1+96]
    return mouth(c*(x-x0)+s*(y-y0),s*(x-x0)-c*(y-y0),face(colors)|wall(colors))


def observe(inputs,constants):
    require(constants==[{},{}])
    try:
        centre,notch = locate(inputs)
        # Bind only the strip centre for this call. All rejection tests stay identical.
        original = prior.transect
        measured = FunctionType(original.__code__,dict(original.__globals__,CENTRE=centre),
                                original.__name__,original.__defaults__,original.__closure__)(inputs)
        status = prior.classify(measured)
        require(status==('GAP' if notch else 'CONTINUOUS'))
        return dict(surface=status,measurement=measured,centre=centre)
    except (Unreadable,np.linalg.LinAlgError):
        return dict(surface='UNKNOWN',measurement=None,centre=None)


@contextmanager
def channel():
    with patch.multiple(bridge,__file__=__file__,SHAPE=SHAPE,calibration=empty),bridge.channel({},{}) as camera:
        yield camera


if __name__=='__main__':
    with patch.multiple(bridge,SHAPE=SHAPE,calibration=empty,observe=observe):
        bridge.worker()
