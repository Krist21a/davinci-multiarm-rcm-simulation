"""Per-view optical evidence only: measured gap-to-bank contacts and veto witness pixels."""
import json
import sys

import numpy as np
import torch

import s2q2_optics_v1 as old
from s2q2_pipe_v1 import receive
from s2q2_veto_witness_v1 import witness


def optical(reader,d,img,k):
    im,z=img;xy,vis,_,_,off,mask,_,_=d;ox,oy=off
    lk=k.copy();lk[2:]-=off
    _,reason=reader._aperture((xy,vis),np.where(mask==5,6,mask),z[oy:oy+128,ox:ox+128],lk)
    tip=xy[:2].mean(0);tx,ty=np.rint(tip).astype(int)
    out=dict(reason=reason,tip=(tip+off).tolist(),tile=off.tolist(),veto=[],contacts=[],valid_gap=None,local=None,usable=False)
    if reason not in (None,'flush_or_foreground_veto'):return out
    w=witness(reader,d,z,k)
    out.update(veto=[[x,y,float(z[y,x])] for x,y in w['veto']],local=w['local'])
    out['valid_gap']=int(sum(z[y,x]>0 for x,y in w['local']))
    if not(16<=tx<=112 and 16<=ty<=112) or np.linalg.norm(tip-xy[2])>6*k[0]/457.2:return out
    dy,dx=np.ogrid[-4:5,-4:5]
    if np.any(mask[ty-4:ty+5,tx-4:tx+5][dx*dx+dy*dy<=16]==4):return out
    out['usable']=True
    for x,y in w['local']:
        if z[y,x]<=0:continue
        for ax,ay in ((-1,0),(1,0),(0,-1),(0,1)):
            bx,by=x+ax,y+ay;lx,ly=bx-ox,by-oy
            if not (0<=lx<128 and 0<=ly<128):continue
            side=int(mask[ly,lx])
            if side not in (2,3) or z[by,bx]<=0:continue
            if abs(float(z[y,x])-float(z[by,bx]))>.0015:continue
            if np.abs(im[y,x].astype(int)-im[by,bx]).max()>24:continue
            out['contacts'].append([x,y,bx,by,side,float(z[y,x])])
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
            packet=receive(sys.stdin.buffer)
            if packet is None:break
            f,(ref,now)=packet;assert abs(f-640/np.tan(np.deg2rad(35)))<1e-6
            k=np.array([f,f,255.5,255.5],np.float32)
            token=torch.from_numpy(old.assets.image_channels(*ref))[None].cuda().contiguous(memory_format=torch.channels_last)
            _,p=reader.forward(net,[(token,*now,k)])
            print(json.dumps(optical(reader,next(reader.decode(p)),now,k),separators=(',',':'),allow_nan=False),flush=True)


if __name__=='__main__':main()
