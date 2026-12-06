"""Offline sensor-only witness of the frozen intact-reference and partial-head paths."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import torch

import s2q2_fit_v1 as head
import s2q2_optics_v1 as opt
from s2q2_pipe_v1 import receive
from s2q3_refdiag_tap_v1 import observe


def witness(loc):
    if loc.get('reason')!='no_aperture':return dict(stage='other_geometry',bad=[])
    valid=loc['valid']
    if not valid[:3].all():return dict(stage='missing_entry_stations',valid=valid.tolist(),bad=[])
    for i in (0,1):
        if not loc['memo'].get((i,i+1),False):return dict(stage='bank_path',segment=i,bad=[])
    bad=[]
    for i in (0,1):
        uv,c,K=loc['uv'],loc['centres'],loc['K']
        f=np.linspace(0,1,1+max(2,int(np.ceil(np.linalg.norm(uv[i+1]-uv[i])))))[:,None]
        q=c[i]*(1-f)+c[i+1]*f
        x,y=np.rint(K[2:]-K[:2]*q[:,:2]/q[:,2,None]).astype(int).T
        if not ((x>=0)&(x<len(loc['mask']))&(y>=0)&(y<len(loc['mask']))).all():
            return dict(stage='outside',segment=i,bad=bad)
        z=loc['depth'][y,x];mask=loc['mask'][y,x]
        for j in np.flatnonzero(~(np.isin(mask,[0,2,3])&(abs(z-q[:,2])<=.002))):
            bad.append(dict(x=int(x[j]+loc['ox']+384),y=int(y[j]+loc['oy']+224),seg=i,
                label=int(mask[j]),depth=float(z[j]),expected=float(q[j,2])))
    return dict(stage='centerline' if bad else 'intact',bad=bad)


def main():
    assert __debug__ and sys.flags.dont_write_bytecode
    opt.assets.install_numeric_shims();sys.path.insert(0,str(opt.assets.REPO/'scripts/vision'))
    weights=opt.assets.REPO/'validation/task/markerless_stage2_v1/s2q2_partial_heads_v1_1/heads.npz'
    opt.install_audit(opt.assets.BUNDLE,dict(slit=opt.MODEL,q2=weights))
    import s2u3b1_slit_reader_v5_1 as r
    from s2u3b_slit_net_v5 import SlitLipTrackNetV5
    r.strict_slit_math();net=SlitLipTrackNetV5('hd')
    net.load_state_dict(torch.load(opt.assets.checked(opt.MODEL,opt.PIN),map_location='cpu',weights_only=True)['model'])
    net=net.requires_grad_(False).cuda().to(memory_format=torch.channels_last).eval()
    tap=[];net.up2.register_forward_hook(lambda m,i,o:tap.append(o))
    with np.load(opt.assets.checked(weights,'4819f8e97fbbfa7e0fa66bd2c59bfe7ae89662afda2d7c49df14600e19e2e3b7'),allow_pickle=False) as a:
        model={key[7:]:a[key] for key in a.files if key.startswith('single_')}
    print(json.dumps(dict(ready=True)),flush=True)
    with torch.inference_mode():
        while (msg:=receive(sys.stdin.buffer)) is not None:
            focal,(ref,now)=msg;k=np.array([focal,focal,255.5,255.5],np.float32)
            tap.clear();token,p=r.forward(net,[(None,*ref,k)]);decoded=next(r.decode(p))
            geometry,loc=observe(r.read_geometry,decoded,ref[1],k,work=False,prior=None)
            ok=bool(geometry['uncut']);w=witness(loc)
            if w['stage']=='intact':assert ok
            if w['stage']=='centerline':assert not ok and geometry['reason']=='no_aperture'
            score=None;reason='no_committed_reference';center=None
            if ok:
                reader=SimpleNamespace(forward=lambda m,its:r.forward(m,[(token,*its[0][1:])]),decode=r.decode,_aperture=r._aperture)
                d,reason=opt.describe(now,k,reader,net,tap)
                if d is not None:
                    x,uv=d;score=float(head.sigmoid(head.logits(x[None],model))[0]);center=uv.tolist()
            print(json.dumps(dict(uncut=ok,ref_reason=geometry['reason'],witness=w,score=score,reason=reason,center=center),
                allow_nan=False),flush=True)


if __name__=='__main__':main()
