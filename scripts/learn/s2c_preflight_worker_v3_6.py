"""Blank channel smoke and independent ready replay. No study paths or scorer in worker."""
import json
from multiprocessing import shared_memory
import os
import sys

import numpy as np

import s2c_online_perception_v3_6 as optics
import s2c_preflight_worker_v3 as frozen
from s2c_online_perception_v3_6 import validate_request


def main(name,mode):
    assert mode in ('ready','timing','pair')
    optics.install_boundary();w=optics.OpticalWorker()
    comparator=w.optics.fast.Reader(w.cad,w.features,512) if mode=='pair' else None
    shm=shared_memory.SharedMemory(name=name)
    try:
        rgb=np.ndarray((960,1280,3),np.uint8,buffer=shm.buf)
        depth=np.ndarray((960,1280),np.float32,buffer=shm.buf,offset=rgb.nbytes)
        frozen.send(dict(ready=True,mode=mode,pid=os.getpid(),legacy_comparator=mode=='pair',synthetic_warmups=5,
            hit_pixel_audit=frozen.synthetic_surface(w) if mode=='pair' else None))
        for line in sys.stdin:
            msg=json.loads(line)
            if optics.is_wake(msg):
                frozen.send(w.wake());continue
            assert type(msg) is dict and set(msg)=={'observation','family'}
            o=msg['observation'];assert validate_request(o)
            if mode=='ready':
                assert msg['family']=='ready' and o['state']=='HOLD' and o['reference']
                w.refs['HOLD']=[];w.pending=None;frozen.send(w.decide(o,rgb,depth));continue
            assert o['state']=='WORK' and msg['family']=='work'
            if mode=='pair':
                frozen.send(frozen.compared(w,comparator,rgb,depth,o));continue
            if o['reference']:w.refs['WORK']=None
            out=w.decide(o,rgb,depth)
            if o['reference']:
                # Paired image timing only, never a live credential or a control input.
                assert w.pending is not None and w.pending['value']['token'] is not None
                w.refs['WORK']=dict(tick=o['tick'],value=dict(token=w.pending['value']['token']))
                w.pending=None
            frozen.send(out)
    finally:
        shm.close();w.close()


if __name__=='__main__':main(*sys.argv[1:])
