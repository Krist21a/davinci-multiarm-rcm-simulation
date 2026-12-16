"""Observe frozen HOLD flow predicates for the same reference. No reference commit interface."""
import json
import sys

import numpy as np


def predicates(reader,ref,cur,pred):
    from scipy import ndimage
    xy,seen,_ = ref
    target,visible,mask = reader.unpack(pred)
    fwd,bwd = (pred[k][0].float().cpu().numpy() for k in ('forward','backward'))
    now,good = reader.track(xy,target,fwd,bwd,seen,visible)
    uv = ((now+.5)/4-.5).reshape(-1,2)
    delta = np.stack([ndimage.map_coordinates(d,uv[:,::-1].T,order=1,mode='constant',cval=np.nan)
                      for d in bwd],1).reshape(4,4,2)
    cycle = np.linalg.norm(now+delta-xy,axis=2)
    distance = np.linalg.norm(now-target,axis=2)
    steps = dict(reference=seen,current=visible,cycle=cycle<=1.5,agreement=distance<=4.)
    cumulative = {}
    ok = np.ones_like(seen)
    for key,test in steps.items():
        ok &= test
        cumulative[key] = ok.sum(0).tolist()
    assert np.array_equal(ok,good)
    xyz = reader.lift(mask,cur[1],now,cur[2],good)
    cumulative['depth'] = np.isfinite(xyz).all(2).sum(0).tolist()
    return dict(raw_visible=visible.sum(0).tolist(),surviving=cumulative),xyz


def run():
    import torch
    import s2c_optical_assets_v1 as assets
    import s2b_m6a_worker_v2 as worker
    from s2q2_pipe_v1 import receive

    assets.install_numeric_shims()
    sys.path.insert(0,str(assets.REPO/'scripts/vision'))
    worker.frozen.install_audit()
    import s2u3a_outboard_reader_v2 as reader
    observer,_ = worker.load_worker(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    worker.prewarm(observer,torch)
    print(json.dumps(dict(ready=True)),flush=True)
    cached = None
    with torch.inference_mode():
        while (request:=receive(sys.stdin.buffer)) is not None:
            f,(origin,now) = request
            k = np.array([f,f,255.5,255.5],np.float32)
            if all(np.array_equal(a,b) for a,b in zip(origin,now)):
                x = np.ascontiguousarray(assets.image_channels(*origin))
                pred,_,token = observer.infer(x,k,None)
                ref = observer.reference_fn(pred,origin[1],k)
                cached = f,origin,token,ref
                out = dict(measurement=observer.decide_fn(ref[2],ref[2]),flow=None)
            else:
                assert cached is not None and cached[0]==f
                assert all(np.array_equal(a,b) for a,b in zip(cached[1],origin))
                _,_,token,ref = cached
                pred,_,_ = observer.infer(np.ascontiguousarray(assets.image_channels(*now)),k,token)
                result = observer.measure_fn(ref,pred,now[1],k)
                flow,xyz = predicates(reader,ref,(*now,k),pred)
                assert observer.decide_fn(ref[2],xyz)==result
                out = dict(measurement=result,flow=flow)
            print(json.dumps(out,allow_nan=False,default=lambda x:x.item()),flush=True)


if __name__=='__main__':
    run()
