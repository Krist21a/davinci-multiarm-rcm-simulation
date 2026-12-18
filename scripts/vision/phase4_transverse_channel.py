"""A parked WORK pair plus optical stations and axes. No stage, commands or scenario."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from multiprocessing import shared_memory
from pathlib import Path
import subprocess
import sys

import numpy as np

if __name__=='__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('vision','learn')]

import phase4_narrow_channel as bridge
import phase4_work_window as window
import phase4_transverse_observer as reader
from phase4_transverse_observer import require
from phase4_hold_alignment_worker import intrinsics

K = np.array([window.FOCAL]*2+[(n-1)*.5 for n in window.SHAPE[::-1]])
SCALE = K[0]/intrinsics(10)[0]
SIZE = 8*int(np.prod(window.SHAPE))


def buffers(block):
    h,w = window.SHAPE
    def frame(i):
        return (np.ndarray((h,w,3),np.uint8,buffer=block.buf,offset=i),
                np.ndarray((h,w),'<f4',buffer=block.buf,offset=i+3*h*w),
                np.ndarray((h,w),bool,buffer=block.buf,offset=i+7*h*w))
    return frame(0),frame(SIZE)


def worker():
    init = bridge.receive(sys.stdin)
    require(set(init)=={'memory'})
    block = shared_memory.SharedMemory(name=init['memory'])
    try:
        pair = buffers(block)
        for frame in pair:
            for a in frame:
                a.flags.writeable = False
        np.linalg.lstsq(np.eye(3),np.ones(3),rcond=None)
        np.median(np.arange(5.))
        reader.local.fftconvolve(np.eye(4),np.eye(4))
        sys.addaudithook(bridge.restricted)
        bridge.write(sys.stdout,dict(ready=True))
        previous = None
        seen = set()
        while True:
            spec = bridge.receive(sys.stdin)
            if spec=='stop':
                return
            require(set(spec)=={'anchor','inner','u','chord'})
            for rgb,z,valid in pair:
                require(np.isfinite(z).all() and np.array_equal(z>0.,valid))
            ids = [bridge.optics.fingerprint(f) for f in pair]
            fixed = [ids[0],spec['anchor'],spec['u'],spec['chord']]
            require((previous is None or fixed==previous) and ids[1] not in seen and ids[0]!=ids[1])
            previous = fixed
            seen.add(ids[1])
            a,b = (f[:2] for f in pair)
            result = reader.observe(a,b,b,np.asarray(spec['anchor']),np.asarray(spec['inner']),
                                    K,SCALE,spec['u'],spec['chord'])
            bridge.write(sys.stdout,dict(ids=ids,result=result))
    finally:
        block.close()


@contextmanager
def channel():
    block = shared_memory.SharedMemory(create=True,size=2*SIZE)
    try:
        pair = buffers(block)
        with ThreadPoolExecutor(max_workers=1) as pool:
            proc = subprocess.Popen([sys.executable,'-I','-B',str(Path(__file__).resolve())],
                                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
            try:
                def receive():
                    return pool.submit(bridge.receive,proc.stdout).result(timeout=20)
                bridge.write(proc.stdin,dict(memory=block.name))
                require(receive()==dict(ready=True))

                def read(a,b,anchor,inner,u,chord):
                    ids = [bridge.optics.fingerprint(f) for f in (a,b)]
                    for src,dst in zip((a,b),pair,strict=True):
                        for x,y in zip(src,dst,strict=True):
                            require(x.shape==y.shape and x.dtype==y.dtype and not x.flags.writeable)
                            np.copyto(y,x,casting='no')
                    bridge.write(proc.stdin,dict(anchor=anchor,inner=inner,u=u,chord=chord))
                    receipt = receive()
                    require(receipt['ids']==ids)
                    return receipt
                yield read
                bridge.write(proc.stdin,'stop')
                require(proc.wait(timeout=10)==0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=10)
                proc.stdin.close()
                proc.stdout.close()
    finally:
        block.close()
        block.unlink()


if __name__=='__main__':
    worker()
