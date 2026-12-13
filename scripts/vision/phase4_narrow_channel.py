"""Single-writer shared-memory bridge for the narrow camera. No paths in the protocol."""
from contextlib import contextmanager
import json
from multiprocessing import shared_memory
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import phase4_narrow_observer as optics

BYTES = int(np.prod(optics.SHAPE))*8
LIMIT_MS = 200.


def require(value):
    if not value:
        raise ValueError('invalid narrow camera packet')


def images(shm):
    h,w = optics.SHAPE
    rgb = np.ndarray((h,w,3),np.uint8,buffer=shm.buf)
    depth = np.ndarray((h,w),'<f4',buffer=shm.buf,offset=rgb.nbytes)
    valid = np.ndarray((h,w),bool,buffer=shm.buf,offset=rgb.nbytes+depth.nbytes)
    return rgb,depth,valid


def write(stream,msg):
    stream.write(json.dumps(msg,allow_nan=False,separators=(',',':'))+'\n')
    stream.flush()


def receive(stream):
    data = stream.readline()
    if not data:
        raise EOFError('camera pipe closed')
    return json.loads(data)


def restricted(event,args):
    if event=='open' or event.startswith(('socket.','subprocess.','os.system','os.listdir','os.scandir')):
        raise PermissionError('no files or network in optical worker')


def worker():
    init = receive(sys.stdin)
    require(set(init)=={'memory','models','selection'})
    shm = shared_memory.SharedMemory(name=init['memory'])
    try:
        inputs = images(shm)
        for a in inputs:
            a.flags.writeable = False
        obs = optics.Observer(init['models'],init['selection'])
        # Resolve lazy NumPy imports before closing file access.
        np.polyfit(np.arange(4.),np.arange(4.),1)
        np.median(np.arange(5.))
        np.linalg.lstsq(np.eye(3),np.ones(3),rcond=None)
        sys.addaudithook(restricted)
        write(sys.stdout,{'ready':True})
        while True:
            op = receive(sys.stdin)
            if op=='stop':
                return
            if op=='reset':
                obs.reset()
                write(sys.stdout,{'reset':True})
                continue
            require(op=='capture')
            write(sys.stdout,obs.observe(inputs))
    finally:
        shm.close()


class Camera:
    def __init__(self,proc,shm):
        self.proc = proc
        self.buffer = images(shm)
        self.fault = True

    def call(self,op):
        write(self.proc.stdin,op)
        return receive(self.proc.stdout)

    def reset(self):
        require(self.call('reset')=={'reset':True})
        self.fault = False

    def read(self,inputs):
        start = perf_counter_ns()
        for dest,source in zip(self.buffer,inputs,strict=True):
            require(source.dtype==dest.dtype and source.shape==dest.shape)
            np.copyto(dest,source,casting='no')
        write(self.proc.stdin,'capture')
        digest = optics.fingerprint(inputs)
        result = receive(self.proc.stdout)
        require(result['digest']==digest)
        self.fault |= not result['bound']
        if self.fault:
            result.update(optics.UNKNOWN,bound=False)
        elapsed = (perf_counter_ns()-start)*1e-6
        if elapsed>LIMIT_MS:
            self.fault = True
            result.update(optics.UNKNOWN,bound=False)
        return dict(result=result,ms=elapsed,late=elapsed>LIMIT_MS)


@contextmanager
def channel(models=None,selection=None):
    block = shared_memory.SharedMemory(create=True,size=BYTES)
    proc = None
    try:
        proc = subprocess.Popen([sys.executable,'-I','-B',str(Path(__file__).resolve())],
                                stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        write(proc.stdin,dict(memory=block.name,models=models,selection=selection))
        require(receive(proc.stdout)=={'ready':True})
        yield Camera(proc,block)
        write(proc.stdin,'stop')
        require(proc.wait(timeout=15)==0)
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)
            proc.stdin.close()
            proc.stdout.close()
        block.close()
        block.unlink()


if __name__=='__main__':
    worker()
