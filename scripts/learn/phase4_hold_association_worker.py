"""Read-only frozen HD flow diagnostics. No motion commands, frame identity or geometry."""
import json
import sys

import numpy as np

import phase4_hold_alignment_worker as field
from phase4_hold_alignment_worker import native
import phase4_hold_drift_pixels as trace

SHAPE = native.SHAPE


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
    k = np.array(native.K,np.float32)
    with torch.inference_mode():
        for _ in range(5):
            observer.infer(np.zeros((4,*SHAPE),np.float32),k,None)
        torch.cuda.synchronize()
        print(json.dumps(dict(ready=True)),flush=True)
        while (tag:=sys.stdin.buffer.read(1))!=b'X':
            if len(tag)!=1 or tag[0]>=len(field.OFFSETS):
                raise ValueError('wrong alignment')
            frames = native.receive(sys.stdin.buffer)
            if frames is None:
                raise ValueError('truncated frame')
            k = np.array(field.intrinsics(tag[0]),np.float32)
            first,second = frames
            pred,_,token = observer.infer(np.ascontiguousarray(assets.image_channels(*first)),k,None)
            ref = observer.reference_fn(pred,first[1],k)
            assert tag[0]==10 and not all(np.array_equal(a,b) for a,b in zip(first,second))
            cur,_,_ = observer.infer(np.ascontiguousarray(assets.image_channels(*second)),k,token)
            reading = observer.measure_fn(ref,cur,second[1],k)
            flow,xyz = trace.record(reader,ref,(*second,k),cur)
            assert observer.decide_fn(ref[2],xyz)==reading
            reply = dict(flow=flow,reading=reading,alignment=tag[0])
            print(json.dumps(reply,allow_nan=False,default=lambda v:v.item()),flush=True)


if __name__=='__main__':
    run()
