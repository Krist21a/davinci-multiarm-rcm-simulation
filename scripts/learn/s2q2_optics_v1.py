"""Isolated Q2 frozen optical feature worker. No scores, labels, file IDs or motion."""
import base64
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import s2c_optical_assets_v1 as assets
from s2c_online_perception_v1 import install_audit
from s2q2_pipe_v1 import receive


MODEL=Path('F:/davinci_m5_learn/markerless_stage2_models_v1/u3b/slit_v5_hd.pt')
PIN='e5c9667fca05f788a09df59a4006850818f973bf10ace7e9a103c410df32216a'
DIMS=(576,1536)


def pool(raw):
    h,w,c=raw.shape
    assert (h,w)==(32,32) and raw.dtype==np.float32
    return raw.reshape(8,4,8,4,c).mean(axis=(1,3)).transpose(2,0,1).reshape(-1)


def unpack_crop(img,center):
    x,y=center
    rgb,z=(a[y-16:y+16,x-16:x+16] for a in img)
    assert rgb.shape==(32,32,3) and z.shape==(32,32)
    return rgb.astype(np.float32)/255,z


def describe(img,k,reader,net,tap):
    tap.clear()
    _,out=reader.forward(net,[(None,*img,k)])  # self reference: this branch never needs another exposure
    xy,vis,_,_,off,mask,_,_=next(reader.decode(out));ox,oy=off
    local=k.copy();local[2:]-=off
    apex,reason=reader._aperture((xy,vis),np.where(mask==5,6,mask),img[1][oy:oy+128,ox:ox+128],local)
    if apex is None:return None,'aperture:'+str(reason)
    tip=xy[:2].mean(0)
    if np.linalg.norm(tip-apex)>6*k[0]/457.2:return None,'frontier_apex_disagreement'
    x,y=np.rint(tip).astype(int)
    gx,gy=x//4,y//4
    if not (16<=x<=112 and 16<=y<=112 and 4<=gx<=28 and 4<=gy<=28):return None,'roi_outside_tile'
    yy,xx=np.ogrid[-4:5,-4:5]
    if np.any(mask[y-4:y+5,x-4:x+5][xx*xx+yy*yy<=16]==4):return None,'endpoint_tool'
    center=off+[x,y];rgb,z=unpack_crop(img,center);v=z>0
    dz=np.zeros_like(z)
    if v.any():dz[v]=np.clip((z[v]-np.median(z[v]))*250,-1,1)
    raw=pool(np.dstack((rgb,dz,v.astype(np.float32))))
    u=tap.pop()
    assert u.shape==(2,64,32,32) and u.dtype==torch.float32
    deep=u[1,:,gy-4:gy+4,gx-4:gx+4].reshape(64,2,4,2,4).mean((2,4)).flatten().cpu().numpy()
    vec=np.concatenate((deep,raw));assert vec.shape==(DIMS[0],) and np.isfinite(vec).all()
    return (vec,center),None


def paired(before,now,a,b):
    x,center=b
    rgb,z=unpack_crop(now,center);old,z0=unpack_crop(before,center)
    va,vb=z0>0,z>0;both=va&vb
    dz=np.where(both,np.clip((z-z0)*250,-1,1),np.float32(0))
    delta=pool(np.dstack((rgb-old,dz,va.astype(np.float32),vb.astype(np.float32))))
    vec=np.concatenate((x,x-a[0],delta));assert vec.shape==(DIMS[1],) and np.isfinite(vec).all()
    return vec


def packed(x):
    return None if x is None else base64.b64encode(np.asarray(x,dtype='<f4').tobytes()).decode('ascii')


def main():
    assert __debug__ and sys.flags.dont_write_bytecode
    assets.install_numeric_shims();sys.path.insert(0,str(assets.REPO/'scripts/vision'))
    install_audit(assets.BUNDLE,{'slit':MODEL})
    import s2u3b1_slit_reader_v5_1 as reader
    from s2u3b_slit_net_v5 import SlitLipTrackNetV5
    assert not any(any(t in n for t in ('sim_world','supervision','ground_truth','s2q1_','s2q1b_','s2q2_fit','s2q2_run')) for n in sys.modules)
    reader.strict_slit_math();checkpoint=torch.load(assets.checked(MODEL,PIN),map_location='cpu',weights_only=True)
    assert checkpoint['view']=='hd' and not (torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32)
    net=SlitLipTrackNetV5('hd');net.load_state_dict(checkpoint['model'],strict=True)
    net=net.requires_grad_(False).cuda().to(memory_format=torch.channels_last).eval()
    tap=[];net.up2.register_forward_hook(lambda _m,_i,o:tap.append(o))
    print(json.dumps({'ready':True}),flush=True)
    with torch.inference_mode():
        while True:
            data=receive(sys.stdin.buffer)
            if data is None:break
            focal,(before,now)=data
            assert abs(focal-640/np.tan(np.deg2rad(35)))<1e-6
            k=np.array([focal,focal,255.5,255.5],np.float32)
            start=time.perf_counter_ns()
            b,reason=describe(now,k,reader,net,tap);single_end=time.perf_counter_ns()
            x=b[0] if b is not None else None;v=None;reason2=reason
            if b is not None:
                a,missing=describe(before,k,reader,net,tap)
                if a is None:reason2='previous:'+missing
                else:v=paired(before,now,a,b)
            elapsed=time.perf_counter_ns()
            print(json.dumps(dict(features=[packed(x),packed(v)],reasons=[reason,reason2],
                compute_ms=[(single_end-start)/1e6,(elapsed-start)/1e6]),allow_nan=False,separators=(',',':')),flush=True)


if __name__=='__main__':main()
