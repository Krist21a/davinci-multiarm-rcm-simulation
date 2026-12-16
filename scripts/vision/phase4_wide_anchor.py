"""Measure each bank beside its own exposed fixed-edge patch. No state or control output."""
from contextlib import contextmanager
import math
from pathlib import Path
import sys
from types import FunctionType
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_wide_mouth as mouth
from phase4_wide_mouth import prior,bridge,SHAPE,CROP,require,Unreadable,face,empty


def anchored(d,z,top,edge,lip,z0,inner,stock):
    # Independent rays from the same bank, outside the entire four-pixel measurement.
    sign = -1. if np.all(inner[top]<0.) else 1.
    require(np.all(sign*inner[top|edge]>=0.) and np.all(np.abs(inner[top|edge])<=2.))
    side = ((inner>=-6.)&(inner< -2.)) if sign<0. else ((inner>=2.)&(inner<6.))
    patch_rays = side&(d>=.5)&(d<3.5)
    require(patch_rays.sum()>=9 and stock[patch_rays].all() and not ((top|edge)&patch_rays).any()
            and np.all((z[patch_rays]>100.)&(z[patch_rays]<170.)))
    # Fit the same profile with more fixed-end evidence. The original residual
    # tests also run separately: including a good patch cannot dilute a bad strip.
    slope,offset,residual = prior.curve(d,z,top|patch_rays,edge,lip,z0)
    native = np.r_[top[top|patch_rays],np.ones(edge.sum(),dtype=bool)]
    residual = residual[native]
    require(.25<=np.std(residual)<=.85 and np.max(abs(residual))<=2.)
    return slope,offset,residual


def measure(inputs,centre):
    rgb,depth,_ = inputs
    mask = face(rgb[CROP])
    mid,base,a,_ = prior.fixed_edge(mask,depth)
    c,s = math.cos(a),math.sin(a)
    x0,y0 = int(mid)-48,int(base)-55
    require(x0>=384 and y0>=224 and x0+96<=896 and y0+96<=736)
    y,x = np.mgrid[y0:y0+96,x0:x0+96]
    inner = c*(x-mid)+s*(y-base)-centre
    stock = mask[y-224,x-384]

    def fit(*args):
        return anchored(*args,inner,stock)

    original = prior.transect
    method = FunctionType(original.__code__,dict(original.__globals__,CENTRE=centre,curve=fit),
                          original.__name__,original.__defaults__,original.__closure__)
    return method(inputs)


def observe(inputs,constants):
    require(constants==[{},{}])
    try:
        centre,notch = mouth.locate(inputs)
        measured = measure(inputs,centre)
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
