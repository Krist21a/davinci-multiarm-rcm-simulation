"""Frozen HD network at its original pitch on a smaller measured field of view."""
import json
import struct
import sys

import numpy as np

from phase4_hold_pixels import evidence
from s2q2_pipe_v1 import take

SHAPE = (320,352)
K = (914.0147243149534,914.0147243149534,175.5,159.5)


def receive(stream):
    flag = stream.read(1)
    if flag==b'X':
        return None
    if flag!=b'Q' or struct.unpack('<d',take(stream,8))[0]!=K[0]:
        raise ValueError('unbound optics')
    pixels = []
    size = SHAPE[0]*SHAPE[1]
    for _ in range(2):
        rgb = np.frombuffer(take(stream,size*3),np.uint8).reshape(*SHAPE,3)
        z = np.frombuffer(take(stream,size*4),'<f4').reshape(SHAPE)
        if not (np.isfinite(z).all() and z.min()>=0. and z.max()<.30):
            raise ValueError('bad depth')
        pixels.append((rgb,z))
    return pixels


def facts(reader,mask,xy,visible,xyz):
    # Keep the original counters, ensuring the diagnostic cannot index outside this smaller sensor.
    assert mask.shape==SHAPE
    outside = (xy>np.array(SHAPE[::-1])-1).any(2)
    assert not np.isfinite(xyz[outside]).any()
    return evidence(reader,mask,np.where(outside[:,:,None],-1.,xy),visible,xyz)


def run():
    import torch
    import s2c_optical_assets_v1 as assets
    import s2b_m6a_worker_v2 as worker
    assets.install_numeric_shims()
    sys.path.insert(0,str(assets.REPO/'scripts/vision'))
    worker.frozen.install_audit()
    import s2u3a_outboard_reader_v2 as reader
    observer,_ = worker.load_worker(0)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    k = np.array(K,np.float32)
    with torch.inference_mode():
        for _ in range(5):
            observer.infer(np.zeros((4,*SHAPE),np.float32),k,None)
        torch.cuda.synchronize()
        print(json.dumps(dict(ready=True)),flush=True)
        while (frames:=receive(sys.stdin.buffer)) is not None:
            first,second = frames
            pred,_,token = observer.infer(np.ascontiguousarray(assets.image_channels(*first)),k,None)
            ref = observer.reference_fn(pred,first[1],k)
            x,vis,mask = reader.unpack(pred)
            assert np.array_equal(x,ref[0]) and np.array_equal(vis,ref[1])
            reply = dict(measurement=observer.decide_fn(ref[2],ref[2]),
                         facts=facts(reader,mask,x,vis,ref[2]),current=None)
            if not all(np.array_equal(a,b) for a,b in zip(first,second)):
                cur,_,_ = observer.infer(np.ascontiguousarray(assets.image_channels(*second)),k,token)
                now = observer.measure_fn(ref,cur,second[1],k)
                pts,visible,mask = reader.unpack(cur)
                tracked,valid = reader.track(x,pts,cur['forward'][0].float().cpu().numpy(),
                                             cur['backward'][0].float().cpu().numpy(),vis,visible)
                xyz = reader.lift(mask,second[1],tracked,k,valid)
                assert observer.decide_fn(ref[2],xyz)==now
                reply['current'] = dict(measurement=now,facts=facts(reader,mask,tracked,valid,xyz))
            print(json.dumps(reply,allow_nan=False,default=lambda v:v.item()),flush=True)


if __name__=='__main__':
    run()
