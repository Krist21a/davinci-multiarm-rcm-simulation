"""Isolated HOLD pixel diagnostics. No reference commits, joint data or controller."""
import json
import sys

import numpy as np


def evidence(reader,mask,xy,visible,xyz):
    inside = np.isfinite(xy).all(2)&(xy>=0.).all(2)&(xy<=511.).all(2)
    on_sheet = np.zeros_like(inside)
    x,y = np.rint(xy[inside]).astype(int).T
    on_sheet[inside] = mask[y,x]==1
    finite = np.isfinite(xyz).all(2)
    assert not (finite&~(visible&on_sheet)).any()
    counts = {}
    for columns,(lo,hi) in zip(reader.PAIRS,((14.,28.),(8.,18.),(8.,18.)),strict=True):
        i,j = map(reader.COLS.index,columns)
        width = np.linalg.norm(xyz[:,i]-xyz[:,j],axis=1)*1000.
        counts['-'.join(map(str,columns))] = int(((width>=lo)&(width<=hi)).sum())
    return dict(visible=int(visible.sum()),on_sheet=int((on_sheet&visible).sum()),
                lifted=int(finite.sum()),pairs=counts,sheet_pixels=int((mask==1).sum()),
                by_column=finite.sum(0).tolist(),xyz=np.where(finite[...,None],xyz,0.).tolist())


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
    with torch.inference_mode():
        while (request:=receive(sys.stdin.buffer)) is not None:
            f,(first,second) = request
            k = np.array([f,f,255.5,255.5],np.float32)
            x = np.ascontiguousarray(assets.image_channels(*first))
            pred,_,token = observer.infer(x,k,None)
            reference = observer.reference_fn(pred,first[1],k)
            xy,visible,mask = reader.unpack(pred)
            assert np.array_equal(xy,reference[0]) and np.array_equal(visible,reference[1])
            facts = evidence(reader,mask,xy,visible,reference[2])
            initial = observer.decide_fn(reference[2],reference[2])
            assert (initial['action']=='in_band')==(max(facts['pairs'].values())>=3)
            result = dict(measurement=initial,facts=facts,current=None)
            # A duplicated packet is a single exposure. Do not count it as a tracking pair.
            if not all(np.array_equal(a,b) for a,b in zip(first,second)):
                cur,_,_ = observer.infer(np.ascontiguousarray(assets.image_channels(*second)),k,token)
                now = observer.measure_fn(reference,cur,second[1],k)
                pts,vis,mask = reader.unpack(cur)
                tracked,valid = reader.track(xy,pts,cur['forward'][0].float().cpu().numpy(),
                                             cur['backward'][0].float().cpu().numpy(),visible,vis)
                xyz = reader.lift(mask,second[1],tracked,k,valid)
                assert observer.decide_fn(reference[2],xyz)==now
                result['current'] = dict(measurement=now,facts=evidence(reader,mask,tracked,valid,xyz))
            print(json.dumps(result,allow_nan=False,default=lambda x:x.item()),flush=True)


if __name__=='__main__':
    run()
