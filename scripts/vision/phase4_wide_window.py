"""Centre-window transport at the original REVIEW pitch. No virtual image padding."""
from contextlib import contextmanager
import math
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from queue import Queue
from types import FunctionType,SimpleNamespace

import numpy as np

FULL = (960,1280)
SHAPE = (512,512)
ORIGIN = (224,384)
REGION = tuple(slice(v,v+n) for v,n in zip(ORIGIN,SHAPE,strict=True))
FOCAL = FULL[1]*.5/math.tan(math.radians(35.))
ANGLE = 2.*math.atan(.5*SHAPE[1]/FOCAL)
VIEW = (*SHAPE[::-1],math.degrees(ANGLE))
SIZE = 7*math.prod(SHAPE)
WORKER = Path(__file__).resolve().parents[1]/'learn/phase4_wide_window_worker.py'


def check(ok):
    if not ok:
        raise ValueError('invalid native REVIEW window')


def crop(rgb,z):
    check(rgb.shape==(*FULL,3) and z.shape==FULL and rgb.dtype==np.uint8 and z.dtype==np.float32)
    return tuple(np.ascontiguousarray(a[REGION]) for a in (rgb,z))


def planes(memory):
    check(len(memory.buf)>=SIZE)
    rgb = np.ndarray((*SHAPE,3),np.uint8,buffer=memory.buf)
    z = np.ndarray(SHAPE,np.float32,buffer=memory.buf,offset=rgb.nbytes)
    return rgb,z


class Rays:
    """Address the physical sensor window in coordinates of the original calibrated plane."""
    def __init__(self,array):
        check((array.shape==(*SHAPE,3) and array.dtype==np.uint8 or
               array.shape==SHAPE and array.dtype==np.float32) and array.flags.c_contiguous
              and not array.flags.writeable)
        self.array = array
        self.shape = (*FULL,*array.shape[2:])
        self.dtype = array.dtype

    def __getitem__(self,key):
        # Even a single unobserved neighbouring ray, a resample or a second crop is not supported.
        check(type(key) is tuple and key==REGION and not self.array.flags.writeable)
        return self.array


def channel(original):
    """Reuse the original host startup, wake, commit, queue, timeout and cleanup code."""
    f = original.__wrapped__
    g = f.__globals__
    base = g['live'].runner.Pipe
    check(g['W'].name=='s2q3_read_adapter_v1_1.py' and SHAPE==(512,512)
          and tuple(2*i+n for i,n in zip(ORIGIN,SHAPE,strict=True))==FULL)

    class Pipe(base):
        def __init__(self,epoch):
            self.epoch,self.proc,self.q = epoch,None,Queue()
            self.mem = SharedMemory(create=True,size=SIZE)
            self.image,self.depth = planes(self.mem)

    live = SimpleNamespace(runner=SimpleNamespace(Pipe=Pipe))
    return contextmanager(FunctionType(f.__code__,dict(g,W=WORKER,live=live),f.__name__,
                                       f.__defaults__,f.__closure__))


def verify_camera(width,height,degrees):
    check((width,height)==SHAPE[::-1] and math.isfinite(degrees)
          and abs(width*.5/math.tan(math.radians(.5*degrees))-FOCAL)<1.e-8)
