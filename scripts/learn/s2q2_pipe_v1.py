"""Two-exposure binary optical packet transport."""
from contextlib import contextmanager
import json
import struct
import subprocess
import numpy as np
from s2o1_local_pipe_v1_5 import take,RGB,DEPTH


def receive(stream):
    flag=stream.read(1)
    if flag==b'X':return None
    if flag!=b'Q':raise ValueError('missing optical packet marker')
    focal=struct.unpack('<d',take(stream,8))[0]
    assert np.isfinite(focal) and focal>0
    imgs=[]
    for _ in range(2):
        im=np.frombuffer(take(stream,512*512*3),dtype=np.uint8).reshape(RGB)
        z=np.frombuffer(take(stream,512*512*4),dtype='<f4').reshape(DEPTH)
        assert np.isfinite(z).all() and (z>=0).all()
        imgs.append((im,z))
    return focal,imgs


def send(stream,focal,imgs):
    assert len(imgs)==2 and np.isfinite(focal) and focal>0
    stream.write(b'Q'+struct.pack('<d',focal))
    for im,z in imgs:
        assert im.shape==RGB and im.dtype==np.uint8 and z.shape==DEPTH and z.dtype==np.dtype('<f4') and np.isfinite(z).all() and (z>=0).all()
        stream.write(im.tobytes(order='C'));stream.write(z.tobytes(order='C'))
    stream.flush()


@contextmanager
def channel(python,worker):
    proc=subprocess.Popen([str(python),'-B',str(worker)],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        assert json.loads(proc.stdout.readline())=={'ready':True}
        def request(focal,imgs):
            send(proc.stdin,focal,imgs)
            return json.loads(proc.stdout.readline())
        yield request
        proc.stdin.write(b'X');proc.stdin.flush();proc.stdin.close()
        if proc.wait(timeout=30)!=0:raise RuntimeError('optical worker failed to exit cleanly')
    finally:
        if not proc.stdin.closed:proc.stdin.close()
        proc.stdout.close()
        if proc.poll() is None:
            proc.terminate();proc.wait(timeout=20)
