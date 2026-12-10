"""Offline optical comparator only: no dataset paths, labels, simulator, or actuator imports."""
import json
from multiprocessing import shared_memory
import sys

import numpy as np

import s2c_optical_assets_v1 as assets
import s2c_online_perception_v1 as base
import s2c_online_perception_v2 as v2


def send(x):print(json.dumps(x,allow_nan=False,separators=(',',':')),flush=True)


def main(name):
    dep=assets.load_deployment();base.install_audit(assets.BUNDLE,dep['assets'])
    w=v2.OpticalWorker()
    import s2u3a1_fast_pose_reader as old
    original=old.Reader(w.cad,w.features,512)
    shm=shared_memory.SharedMemory(name=name);rgb=np.ndarray((960,1280,3),np.uint8,buffer=shm.buf)
    z=np.ndarray((960,1280),np.float32,buffer=shm.buf,offset=rgb.nbytes);captured=[];roi=w.reader.estimate_roi
    def capture(*args,**kw):
        ans=roi(*args,**kw);captured.append((args,kw,ans));return ans
    w.reader.estimate_roi=capture
    refs={};send(dict(ready=True,synthetic_warmups=5))
    try:
        for s in sys.stdin:
            cmd=json.loads(s)
            if cmd=={'compare':True}:
                (args,kw,new),=captured;captured.clear()
                prior=original.estimate_roi(*args,**kw)
                delta=float(1000*np.linalg.norm(np.subtract(new['tcp_m'],prior['tcp_m']))) if new['accepted'] and prior['accepted'] else None
                send(dict(old_accepted=prior['accepted'],new_accepted=new['accepted'],old_reason=prior['reason'],new_reason=new['reason'],
                    old_fallback=prior['roi_fallback'],new_fallback=new['roi_fallback'],tcp_delta_mm=delta))
                continue
            assert set(cmd)=={'observation','family'} and not captured
            obj,fam=cmd['observation'],cmd['family'];assert v2.validate_request(obj)
            if fam=='primary':
                assert obj['state']=='READ'
                if obj['reference']:w.refs['READ']=None
                ans=w.decide(obj,rgb,z)
                if obj['reference'] and w.pending and w.pending['eligible']:
                    w.refs['READ']=dict(tick=obj['tick'],value=w.pending['value'])
                w.pending=None;send(ans);continue
            if fam=='ready':
                assert obj['state']=='HOLD' and obj['reference']
                w.refs['HOLD']=[];w.pending=None
                ans=w.decide(obj,rgb,z)
                send(ans);w.pending=None;continue
            assert fam in ('work','review') and obj['state']=='WORK'
            if obj['reference']:refs.pop(fam,None)
            else:assert fam in refs
            w.refs['WORK']=refs.get(fam);w.pending=None
            ans=w.decide(obj,rgb,z)
            # The benchmark stores the input image tensor of each known pair, not an
            # action credential. This lets us measure every archived frame even if the
            # initial optical registration or any later decision would hold online.
            if obj['reference']:
                token=None if w.pending is None else w.pending['value']['token']
                if token is None:
                    rc=rgb[224:736,384:896];zc=z[224:736,384:896]
                    x=assets.image_channels(rc,zc)
                    token=w.torch.from_numpy(x)[None].cuda().contiguous(memory_format=w.torch.channels_last)
                    w.torch.cuda.synchronize()
                refs[fam]=dict(tick=obj['tick'],value=dict(token=token))
            send(ans)
    finally:
        shm.close();w.close()


if __name__=='__main__':main(sys.argv[1])
