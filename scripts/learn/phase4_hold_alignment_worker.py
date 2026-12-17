"""One HD observer for each independent pair. The crop offset determines its principal point."""
import json
import sys

import numpy as np

import phase4_pitch_hold_worker as native

# Cover the four stride residues in both axes, breaking the two-pixel tie positively.
OFFSETS = [(x,y) for y in (0,1,-1,2) for x in (0,1,-1,2)]


def intrinsics(index):
    if type(index) is not int or not 0<=index<len(OFFSETS):
        raise ValueError('invalid phase')
    fx,fy,cx,cy = native.K
    dx,dy = OFFSETS[index]
    return fx,fy,cx-dx,cy-dy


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
            if len(tag)!=1 or tag[0]>=len(OFFSETS):
                raise ValueError('wrong alignment')
            frames = native.receive(sys.stdin.buffer)
            if frames is None:
                raise ValueError('truncated frame')
            k = np.array(intrinsics(tag[0]),np.float32)
            first,second = frames
            pred,_,token = observer.infer(np.ascontiguousarray(assets.image_channels(*first)),k,None)
            ref = observer.reference_fn(pred,first[1],k)
            x,vis,mask = reader.unpack(pred)
            assert np.array_equal(x,ref[0]) and np.array_equal(vis,ref[1])
            reply = dict(alignment=tag[0],measurement=observer.decide_fn(ref[2],ref[2]),
                         facts=native.facts(reader,mask,x,vis,ref[2]),current=None)
            if not all(np.array_equal(a,b) for a,b in zip(first,second)):
                cur,_,_ = observer.infer(np.ascontiguousarray(assets.image_channels(*second)),k,token)
                now = observer.measure_fn(ref,cur,second[1],k)
                pts,visible,mask = reader.unpack(cur)
                tracked,valid = reader.track(x,pts,cur['forward'][0].float().cpu().numpy(),
                                             cur['backward'][0].float().cpu().numpy(),vis,visible)
                xyz = reader.lift(mask,second[1],tracked,k,valid)
                assert observer.decide_fn(ref[2],xyz)==now
                reply['current'] = dict(measurement=now,facts=native.facts(reader,mask,tracked,valid,xyz))
            print(json.dumps(reply,allow_nan=False,default=lambda v:v.item()),flush=True)


if __name__=='__main__':
    run()
