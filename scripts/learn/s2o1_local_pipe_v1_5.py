from contextlib import contextmanager
import json
import struct
import subprocess
import numpy as np

RGB=(512,512,3)
DEPTH=(512,512)

def take(stream,n):
    blocks=bytearray()
    while len(blocks)<n:
        b=stream.read(n-len(blocks))
        if not b: raise EOFError('short optical packet')
        blocks.extend(b)
    return blocks

def receive(stream):
    flag=stream.read(1)
    if flag==b'X':return None
    if flag!=b'P':raise ValueError('missing optical packet marker')
    focal=struct.unpack('<d',take(stream,8))[0]
    imgs=[]
    for _ in range(3):
        im=np.frombuffer(take(stream,512*512*3),dtype=np.uint8).reshape(RGB)
        z=np.frombuffer(take(stream,512*512*4),dtype='<f4').reshape(DEPTH)
        imgs.append((im,z))
    return focal,imgs

def send(stream,focal,imgs):
    assert len(imgs)==3 and np.isfinite(focal) and focal>0
    stream.write(b'P'+struct.pack('<d',focal))
    for im,z in imgs:
        assert im.shape==RGB and im.dtype==np.uint8 and z.shape==DEPTH and z.dtype==np.dtype('<f4') and np.isfinite(z).all()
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
