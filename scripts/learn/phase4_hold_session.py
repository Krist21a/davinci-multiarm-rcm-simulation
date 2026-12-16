"""Live shadow. Only identical arrival pixels may reuse the frozen reference inference."""
import json
import sys

import numpy as np

from phase4_hold_pixels import evidence


def same(a,b):
    return all(np.array_equal(x,y) for x,y in zip(a,b,strict=True))


class Session:
    def __init__(self,observer,assets,reader):
        self.observer,self.assets,self.reader = observer,assets,reader
        self.reference = None

    def observe(self,f,frames):
        first,second = frames
        observer,reader = self.observer,self.reader
        k = np.array([f,f,255.5,255.5],np.float32)
        if same(first,second):
            self.reference = None
            x = np.ascontiguousarray(self.assets.image_channels(*first))
            pred,_,token = observer.infer(x,k,None)
            reference = observer.reference_fn(pred,first[1],k)
            xy,visible,mask = reader.unpack(pred)
            if not (np.array_equal(xy,reference[0]) and np.array_equal(visible,reference[1])):
                raise ValueError('reference changed')
            facts = evidence(reader,mask,xy,visible,reference[2])
            initial = observer.decide_fn(reference[2],reference[2])
            if (initial['action']=='in_band')!=(max(facts['pairs'].values())>=3):
                raise ValueError('invalid reference')
            self.reference = f,first,reference,token,dict(measurement=initial,facts=facts)
            return dict(self.reference[-1],current=None)
        if self.reference is None or self.reference[0]!=f or not same(first,self.reference[1]):
            raise ValueError('missing or mismatched HOLD reference')
        _,_,reference,token,initial = self.reference
        xy,visible,_ = reference
        cur,_,_ = observer.infer(np.ascontiguousarray(self.assets.image_channels(*second)),k,token)
        now = observer.measure_fn(reference,cur,second[1],k)
        pts,vis,mask = reader.unpack(cur)
        tracked,valid = reader.track(xy,pts,cur['forward'][0].float().cpu().numpy(),
                                     cur['backward'][0].float().cpu().numpy(),visible,vis)
        xyz = reader.lift(mask,second[1],tracked,k,valid)
        if observer.decide_fn(reference[2],xyz)!=now:
            raise ValueError('inconsistent measurement')
        return dict(initial,current=dict(measurement=now,facts=evidence(reader,mask,tracked,valid,xyz)))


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
    session = Session(observer,assets,reader)
    with torch.inference_mode():
        while (request:=receive(sys.stdin.buffer)) is not None:
            result = session.observe(*request)
            print(json.dumps(result,allow_nan=False,default=lambda x:x.item()),flush=True)


if __name__=='__main__':
    run()
