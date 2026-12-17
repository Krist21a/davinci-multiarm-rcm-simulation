"""Use an independent current-only heat map alongside unchanged bidirectional HD flow."""
import json
import sys

import numpy as np

import phase4_hold_alignment_worker as field
from phase4_hold_alignment_worker import native
from phase4_hold_flow import predicates


def independent(observer,reader,channels,k,reference,paired):
    single,_,_ = observer.infer(channels,k,None)
    # A pair can veto visibility at either level, but does not steer the new peak.
    _,pair_vis,_ = reader.unpack(paired)
    keep = single['visibility'].new_tensor(pair_vis.reshape(1,-1),dtype=single['visibility'].dtype)
    confidence = single['visibility'].masked_fill(keep==0,-1.)
    return dict(paired,heat=single['heat'],visibility=confidence)


def measure(observer,reader,assets,frames,k,locate=independent):
    first,second = frames
    pred,_,token = observer.infer(np.ascontiguousarray(assets.image_channels(*first)),k,None)
    ref = observer.reference_fn(pred,first[1],k)
    x,vis,mask = reader.unpack(pred)
    assert np.array_equal(x,ref[0]) and np.array_equal(vis,ref[1])
    reply = dict(measurement=observer.decide_fn(ref[2],ref[2]),
                 facts=native.facts(reader,mask,x,vis,ref[2]),current=None)
    if all(np.array_equal(a,b) for a,b in zip(first,second,strict=True)):
        return reply
    channels = np.ascontiguousarray(assets.image_channels(*second))
    paired,_,_ = observer.infer(channels,k,token)
    cur = locate(observer,reader,channels,k,ref,paired)
    assert all(cur[key] is paired[key] for key in ('forward','backward','mask'))
    pts,visible,mask = reader.unpack(cur)
    now = observer.measure_fn(ref,cur,second[1],k)
    moved,valid = reader.track(x,pts,cur['forward'][0].float().cpu().numpy(),
                              cur['backward'][0].float().cpu().numpy(),vis,visible)
    log,xyz = predicates(reader,ref,(*second,k),cur)
    assert observer.decide_fn(ref[2],xyz)==now
    reply['current'] = dict(measurement=now,facts=native.facts(reader,mask,moved,valid,xyz))
    reply['filter'] = log['surviving']
    return reply


def serve(locate=independent):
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
    k = np.array(field.intrinsics(10),np.float32)
    with torch.inference_mode():
        for _ in range(5):
            observer.infer(np.zeros((4,*native.SHAPE),np.float32),k,None)
        torch.cuda.synchronize()
        print(json.dumps(dict(ready=True)),flush=True)
        while (tag:=sys.stdin.buffer.read(1))!=b'X':
            if tag!=bytes([10]):
                raise ValueError('wrong window')
            frames = native.receive(sys.stdin.buffer)
            if frames is None:
                raise ValueError('truncated input')
            result = measure(observer,reader,assets,frames,k,locate)
            print(json.dumps(dict(result,alignment=10),allow_nan=False,default=lambda x:x.item()),flush=True)


if __name__=='__main__':
    serve()
