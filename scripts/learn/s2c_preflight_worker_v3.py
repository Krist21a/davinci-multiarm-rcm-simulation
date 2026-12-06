"""One immutable operating mode per optical process. No labels, paths, actuators or scorer."""
import json
import math
from multiprocessing import shared_memory
import os
import sys

import numpy as np

import s2c_online_perception_v2 as v2
import s2c_online_perception_v3 as v3


def send(row):print(json.dumps(row,separators=(',',':'),allow_nan=False),flush=True)


def synthetic_surface(w):
    """Exercise every visible synthetic pixel, not just a single automatic 64-ray sample."""
    fast=w.optics.fast;mesh=w.reader.mesh
    k=np.array([640/math.tan(math.radians(35))]*2+[255.5,255.5],dtype=np.float64)
    result=[]
    for jaw,angle in ((0.,0.),(.23,.17),(.46,-.24)):
        cs,sn=math.cos(angle),math.sin(angle)
        A=np.array([[cs,0.,sn],[0.,1.,0.],[-sn,0.,cs]])
        b=np.array([0.,-.0065,.10]);rz=mesh.render(A,b,jaw,k);ids=np.flatnonzero(np.isfinite(rz))
        assert len(ids)>=10
        maxes=np.zeros(3);calls=0;signs=set();refused=0;mismatch=0
        for i in range(0,len(ids),64):
            part=ids[i:i+64] if len(ids)-i>=10 else ids[-10:]
            use=np.zeros(rz.shape,bool);use.flat[part]=True
            args=(mesh,A,b,jaw,k,rz,rz,use)
            orig=fast.hits(*args);new=w.pose_v3.hits(*args);calls+=1
            if orig is None or new is None:
                mismatch+=int((orig is None)!=(new is None));refused+=1;continue
            assert len(orig[1])==len(new[1])==len(part)
            signs.update(map(int,new[1]))
            maxes=np.maximum(maxes,[np.max(np.abs(a-b)) for a,b in zip(orig,new,strict=True)])
        result.append(dict(jaw_rad=jaw,visible_pixels=len(ids),calls=calls,refused_batches=refused,disagreements=mismatch,jaw_signs=sorted(signs),
            local_max_abs_m=float(maxes[0]),side_max_abs=float(maxes[1]),depth_max_abs_m=float(maxes[2])))
    return result


def compared(w,old,rgb,z,o):
    x,_,_,k=w.packet(rgb,z,o['K'])
    det,_=w._detector_forward(x,k)
    obs=w.optics.detector_mod.observations(det)
    origin=tuple(int(v) for v in det[4][0].cpu().tolist())
    args=(obs,k,float(o['K'][3]),origin,int(w.detector.size))
    def one(reader):
        ans=reader.estimate_roi(*args,rgbd=(rgb,z,o['K']))
        return dict(accepted=bool(ans['accepted']),reason=ans['reason'],fallback=bool(ans['roi_fallback']),
                    tcp=ans.get('tcp_m'))
    return dict(state='WORK',epoch=o['epoch'],tick=o['tick'],new=one(w.reader),old=one(old))


def main(name,mode):
    assert mode in ('timing','pair','ready')
    v3.install_boundary();w=v3.OpticalWorker();refs={};old=None
    if mode=='pair':
        old=w.optics.fast.Reader(w.cad,w.features,512)
    shm=shared_memory.SharedMemory(name=name)
    rgb=np.ndarray((960,1280,3),np.uint8,buffer=shm.buf)
    z=np.ndarray((960,1280),np.float32,buffer=shm.buf,offset=rgb.nbytes)
    send(dict(ready=True,mode=mode,pid=os.getpid(),legacy_comparator=old is not None,synthetic_warmups=5,
        hit_pixel_audit=synthetic_surface(w) if mode=='pair' else None))
    try:
        for line in sys.stdin:
            cmd=json.loads(line);assert set(cmd)=={'observation','family'}
            o,family=cmd['observation'],cmd['family'];assert v2.validate_request(o)
            if mode=='ready':
                assert family=='ready' and o['state']=='HOLD' and o['reference']
                w.refs['HOLD']=[];w.pending=None;send(w.decide(o,rgb,z));continue
            assert family in ('work','review') and o['state']=='WORK'
            if mode=='pair':
                send(compared(w,old,rgb,z,o));continue
            if o['reference']:refs.pop(family,None)
            else:assert family in refs
            w.refs['WORK']=refs.get(family);w.pending=None
            ans=w.decide(o,rgb,z)
            if o['reference']:
                # This is a paired-image benchmark, not a live permit. Retain the
                # reference image tensor even if its optical result was vetoed.
                assert w.pending is not None and w.pending['value']['token'] is not None
                refs[family]=dict(tick=o['tick'],value=dict(token=w.pending['value']['token']))
            send(ans)
    finally:
        shm.close();w.close()


if __name__=='__main__':main(*sys.argv[1:])
