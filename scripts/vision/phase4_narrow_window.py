"""An optically centred native REVIEW sensor with the original narrow pixel pitch."""
from contextlib import contextmanager
import math
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_projected_channel as projected
from phase4_projected_channel import bridge,require,Unreadable
from phase4_narrow_channel import optics

FULL = (1920,2560)
SHAPE = (1280,1728)
ORIGIN = (320,416)
REGION = tuple(slice(x,x+n) for x,n in zip(ORIGIN,SHAPE,strict=True))
FOCAL = FULL[1]/(2*math.tan(math.radians(10.)))
ANGLE = 2*math.atan(SHAPE[1]/(2*FOCAL))
VIEW = SHAPE[1],SHAPE[0],math.degrees(ANGLE)


def offset(key,start,length):
    if isinstance(key,slice):
        require(key.step in (None,1) and key.start is not None and key.stop is not None
                and start<=key.start<key.stop<=start+length)
        return slice(key.start-start,key.stop-start)
    index = np.asarray(key)
    require(index.dtype.kind in 'iu' and index.size and index.min()>=start and index.max()<start+length)
    return index.astype(np.intp,copy=False)-start


class Rays:
    """Only a coordinate translation. Never substitute, resize, pad or clip an unavailable ray."""
    def __init__(self,array):
        require(array.shape[:2]==SHAPE and not array.flags.writeable)
        self.data = array
        self.shape = (*FULL,*array.shape[2:])
        self.dtype = array.dtype

    def __getitem__(self,key):
        y,x = key
        return self.data[offset(y,ORIGIN[0],SHAPE[0]),offset(x,ORIGIN[1],SHAPE[1])]


def crop(arrays):
    require(len(arrays)==3 and all(a.shape[:2]==FULL for a in arrays))
    out = tuple(np.ascontiguousarray(a[REGION]) for a in arrays)
    for a in out:
        a.flags.writeable = False
    return out


def translated(function):
    def on_rays(rgb,depth,valid,reference):
        return function(Rays(rgb),Rays(depth),Rays(valid),reference)
    return on_rays


def bind(function,**changes):
    # Bind only interfaces. The original observer still hashes and validates the entire sensor packet.
    return FunctionType(function.__code__,dict(function.__globals__,**changes),function.__name__,
                        function.__defaults__,function.__closure__)


class Observer(optics.Observer):
    observe = bind(optics.Observer.observe,SHAPE=SHAPE,
                   wall=SimpleNamespace(require=require,Unreadable=Unreadable,read=translated(optics.wall.read)),
                   chord=SimpleNamespace(observe=translated(projected.observe)),
                   contour=translated(optics.contour))


images = bind(bridge.images,optics=SimpleNamespace(SHAPE=SHAPE))
worker = bind(bridge.worker,images=images,optics=SimpleNamespace(Observer=Observer))


@contextmanager
def channel(models=None,selection=None):
    require(optics.SHAPE==FULL and tuple(2*s+n for s,n in zip(ORIGIN,SHAPE,strict=True))==FULL)
    with patch.multiple(bridge,__file__=__file__,images=images,BYTES=8*math.prod(SHAPE)):
        with bridge.channel(models,selection) as reader:
            yield reader


if __name__=='__main__':
    worker()
