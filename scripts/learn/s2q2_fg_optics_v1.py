"""Training diagnostic: bank-like appearance at a witnessed aperture veto, never a certificate."""
import json
import sys

import numpy as np
import torch

import s2q2_optics_v1 as old
from s2q2_pipe_v1 import receive
from s2q2_veto_witness_v1 import witness


def result(reader,decoded,img,k):
    rgb,z=img
    xy,vis,_,_,off,mask,_,_=decoded;ox,oy=off;lk=k.copy();lk[2:]-=off
    _,reason=reader._aperture((xy,vis),np.where(mask==5,6,mask),z[oy:oy+128,ox:ox+128],lk)
    out=dict(reason=reason,call='UNKNOWN',xy=[],features=[])
    if reason!='flush_or_foreground_veto':return out
    w=witness(reader,decoded,z,k);out['xy']=w['veto']
    banks=[]
    for bk in w['banks']:
        x,y=np.array(bk['xy']).T;valid=z[y,x]>0
        color=rgb[y[valid],x[valid]].astype(float)/255
        depth=z[y[valid],x[valid]].astype(float)*1000
        med=np.median(color,axis=0);level=np.median(depth)
        radius=max(2/255,float(np.quantile(np.max(np.abs(color-med),axis=1),.95)))
        width=max(.5,float(np.quantile(np.abs(depth-level),.95)))
        banks.append((med,level,radius,width))
    tip=xy[:2].mean(0);tx,ty=np.rint(tip).astype(int)
    inside=16<=tx<=112 and 16<=ty<=112
    dy,dx=np.ogrid[-4:5,-4:5]
    safe=inside and not np.any(mask[ty-4:ty+5,tx-4:tx+5][dx*dx+dy*dy<=16]==4)
    shape_ok=bool(safe and np.linalg.norm(tip-xy[2])<=6*k[0]/457.2)
    for x,y in out['xy']:
        scores=[max(float(np.max(np.abs(rgb[y,x].astype(float)/255-med)))/radius,
                    abs(float(z[y,x])*1000-level)/width) for med,level,radius,width in banks]
        out['features'].append(min(scores))
    assert len(out['features'])>0 and np.isfinite(out['features']).all()
    out['shape_ok']=shape_ok
    if shape_ok and max(out['features'])<=1:out['call']='PARTIAL'
    return out


def main():
    assert __debug__ and sys.flags.dont_write_bytecode
    old.assets.install_numeric_shims();sys.path.insert(0,str(old.assets.REPO/'scripts/vision'))
    old.install_audit(old.assets.BUNDLE,{'slit':old.MODEL})
    import s2u3b1_slit_reader_v5_1 as reader
    from s2u3b_slit_net_v5 import SlitLipTrackNetV5
    reader.strict_slit_math();net=SlitLipTrackNetV5('hd')
    net.load_state_dict(torch.load(old.assets.checked(old.MODEL,old.PIN),map_location='cpu',weights_only=True)['model'],strict=True)
    net=net.requires_grad_(False).cuda().to(memory_format=torch.channels_last).eval()
    print(json.dumps({'ready':True}),flush=True)
    with torch.inference_mode():
        while True:
            pkt=receive(sys.stdin.buffer)
            if pkt is None:break
            f,(ref,now)=pkt;assert abs(f-640/np.tan(np.deg2rad(35)))<1e-6
            k=np.array([f,f,255.5,255.5],np.float32)
            token=torch.from_numpy(old.assets.image_channels(*ref))[None].cuda().contiguous(memory_format=torch.channels_last)
            _,out=reader.forward(net,[(token,*now,k)])
            print(json.dumps(result(reader,next(reader.decode(out)),now,k),separators=(',',':'),allow_nan=False),flush=True)


if __name__=='__main__':main()
