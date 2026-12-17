"""Rasterize only the first reference endpoint on the forward half of the projected path."""
import sys
from types import FunctionType
from unittest.mock import patch

import numpy as np

from phase4_vertical_tie_worker import Vertical,transport


def forward_pixel(points):
    """Use geometry alone. Never exceed the maximum Euclidean error of ordinary rounding."""
    xy = np.asarray(points,dtype=float)
    if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<3 or not np.isfinite(xy).all():
        raise ValueError('invalid reference projection')
    p = xy[0]
    direction = xy[1]-p
    if not direction@direction>0.:
        raise ValueError('degenerate segment')
    nearest = np.rint(p)
    if (nearest-p)@direction>=0.:
        return nearest
    cells = np.floor(p)+np.array([[0,0],[0,1],[1,0],[1,1]])
    delta = cells-p
    squared = (delta*delta).sum(axis=1)
    eligible = np.flatnonzero((delta@direction>=0.) & (squared<=.5))
    if len(eligible)==0:
        return nearest
    return cells[eligible[np.argmin(squared[eligible])]]


class Raster:
    """Private NumPy binding of the frozen geometry function for one intact reference only."""
    def __init__(self):
        self.count = 0
        self.pending = None

    def __getattr__(self,name):
        return getattr(np,name)

    def linspace(self,start,stop,num):
        values = np.linspace(start,stop,num)
        # Bank continuity uses two-coordinate endpoints. Only station interpolation uses 0..1.
        if np.isscalar(start) or np.isscalar(stop):
            if not (start==0 and stop==1 and num>=3 and self.count<2 and self.pending is None):
                raise ValueError('unexpected centreline')
            self.pending = num
        return values

    def rint(self,points):
        result = np.rint(points)
        if self.pending is not None:
            if result.shape!=(self.pending,2):
                raise ValueError('wrong segment length')
            if self.count==0:
                result[0] = forward_pixel(points)
            self.pending = None
            self.count += 1
        return result


def project_reference(original,decoded,z,k,*,work,prior):
    if work or prior is not None:
        raise ValueError('wrong optical role')
    raster = Raster()
    reader = FunctionType(original.__code__,dict(original.__globals__,np=raster),original.__name__,
                          original.__defaults__,original.__closure__)
    reader.__kwdefaults__ = original.__kwdefaults__
    result = reader(decoded,z,k,work=False,prior=None)
    if raster.pending is not None or (result['uncut'] and raster.count!=2):
        raise ValueError('incomplete centreline')
    return result


class Inward(Vertical):
    def observe_read(self,obj,rgb,z,start):
        if not obj['reference'] or obj['K'][3]!=.30:
            return super().observe_read(obj,rgb,z,start)
        reader = self.optics.slit_reader
        original = reader.read_geometry

        def initial(*args,**kwargs):
            return project_reference(original,*args,**kwargs)

        with patch.object(reader,'read_geometry',initial):
            return super().observe_read(obj,rgb,z,start)


if __name__=='__main__':
    with patch.object(transport.frozen,'Adapter',Inward):
        transport.main(sys.argv[1])
