import json
from multiprocessing import shared_memory
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

import s2c_online_perception_v3_6 as live
import s2c_optical_assets_v1 as assets
import s2q2_fit_v1 as head
import s2q2_optics_v1 as optical

WEIGHTS=assets.REPO/'validation/task/markerless_stage2_v1/s2q2_partial_heads_v1_1/heads.npz'
PIN='4819f8e97fbbfa7e0fa66bd2c59bfe7ae89662afda2d7c49df14600e19e2e3b7'

class Adapter(live.OpticalWorker):
    def __init__(self):
        super().__init__();self.tap=[];self.pred=None
        self.slit.up2.register_forward_hook(lambda m,i,o:self.tap.append(o))
        with np.load(assets.checked(WEIGHTS,PIN),allow_pickle=False) as z:
            self.model={k[7:]:z[k] for k in z.files if k.startswith('single_')}
        assert set(self.model)=={'mean','scale','w','b','v','c'}

    def _slit_forward_only(self,rc,zc,k,obj,state):
        result=super()._slit_forward_only(rc,zc,k,obj,state)
        if hasattr(self,'tap') and state=='READ' and not obj['reference']:
            self.pred=(rc,zc,k,result[1])
        return result

    def reset_episode(self):
        self.refs={'WORK':None,'READ':None,'HOLD':[]};self.pending=None;self.last_tick=self.last_epoch=-1
        self.pred=None;self.tap.clear()

    def decide(self,obj,rgb,z):
        self.tap.clear();self.pred=None
        reply=super().decide(obj,rgb,z);score=None;reason='no_current_forward';center=None
        if self.pred is not None:
            rc,zc,k,p=self.pred;reader=self.optics.slit_reader
            wrapper=SimpleNamespace(forward=lambda *_:(None,p),decode=reader.decode,_aperture=reader._aperture)
            with self.torch.inference_mode():
                assert len(self.tap)==1
                feature,reason=optical.describe((rc,zc),k,wrapper,self.slit,self.tap)
                if feature is not None:
                    x,uv=feature;center=np.asarray(uv).tolist();score=float(head.sigmoid(head.logits(x[None],self.model))[0]);assert np.isfinite(score)
        reply.update(partial_score=score,head_reason=reason,center=center);self.tap.clear();self.pred=None
        return reply

def serve(name):
    deployment=assets.load_deployment();extra=dict(deployment['assets'],pose_kernel=live.v3_3.checked_pose_kernel(),q2=WEIGHTS)
    optical.install_audit(assets.BUNDLE,extra);w=Adapter();mem=shared_memory.SharedMemory(name=name)
    try:
        rgb=np.ndarray((960,1280,3),np.uint8,buffer=mem.buf);z=np.ndarray((960,1280),np.float32,buffer=mem.buf,offset=rgb.nbytes)
        def send(obj):print(json.dumps(obj,separators=(',',':'),allow_nan=False),flush=True)
        send({'ready':True,'warmups':5})
        for line in sys.stdin:
            obj=json.loads(line)
            if obj=={'reset':True}:w.reset_episode();send({'reset':True});continue
            if live.is_wake(obj):send(w.wake());continue
            assert live.validate_request(obj) and obj['state']=='READ'
            send(w.decide(obj,rgb,z))
            if obj['reference']:send(w.commit(sys.stdin.readline()))
    finally:mem.close();w.close()

if __name__=='__main__':serve(sys.argv[1])
