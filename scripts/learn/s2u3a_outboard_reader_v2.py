"""Optical reader only. No acquisition, material geometry, robot pose or command interface."""
import numpy as np
from scipy import ndimage
import torch

from detector_v4_1 import local_dsnt
from s1b_planes_v4 import station_depth

ROWS=(4,6,8,10)
COLS=(1,9,14,22)
PAIRS=((1,22),(1,14),(9,22))


def decide(ref,cur):
    if ref.shape!=(4,4,3) or cur.shape!=ref.shape:
        raise ValueError('4x4 material stations required')
    pools=[]
    for pair in PAIRS:
        i,j=map(COLS.index,pair);lo,hi=(14,28) if pair==PAIRS[0] else (8,18)
        a,b=[1000*np.linalg.norm(p[:,i]-p[:,j],axis=1) for p in (ref,cur)]
        good=np.flatnonzero((a>=lo)&(a<=hi)&(b>=lo)&(b<=hi))
        if len(good)>=3:
            pools.append((pair,good,a[good],b[good]))
            if pair==PAIRS[0]:
                break
    if not pools:
        return dict(action='missing',usable=False,pair=None,rows=[],e_out_mm=None,MAD_out_mm=None,ref_mm=[],cur_mm=[])
    pair,g,a,b=max(pools,key=lambda x:len(x[1]))
    d=a-b;e=float(np.median(d));mad=float(np.median(abs(d-e)))
    act='dispersion' if mad>.15 else 'would_pull' if e>.12 else 'overstretch_veto' if e<-.12 else 'in_band'
    return dict(action=act,usable=act!='dispersion',pair=list(pair),rows=[ROWS[v] for v in g],e_out_mm=e,MAD_out_mm=mad,
                ref_mm=a.tolist(),cur_mm=b.tolist())


def lift(mask,z,xy,k,visible):
    h,w=z.shape; assert mask.shape==z.shape
    out=np.full((4,4,3),np.nan);rad=max(1,round(6*k[0]/457.2))
    sheet=mask==1;inside=ndimage.binary_erosion(sheet)
    for i,j in np.argwhere(visible):
        q=xy[i,j]
        if not np.isfinite(q).all() or min(q)<0 or q[0]>w-1 or q[1]>h-1:
            continue
        x,y=np.rint(q).astype(int)
        if not sheet[y,x]:
            continue
        yy,xx=np.mgrid[max(0,y-rad):min(h,y+rad+1),max(0,x-rad):min(w,x+rad+1)]
        zz=z[yy,xx];dx=xx-q[0];dy=yy-q[1]
        ok=inside[yy,xx]&np.isfinite(zz)&(zz>0)&(dx**2+dy**2<=rad**2)
        val=station_depth(np.column_stack((dx[ok],dy[ok])),zz[ok])
        if val is not None:
            out[i,j]=np.r_[(k[2:]-q)/k[:2],1.]*val
    return out


def track(refxy,curxy,fwd,bwd,refvis,curvis):
    def interp(field,xy):
        uv=((xy+.5)/4-.5).reshape(-1,2)
        return np.stack([ndimage.map_coordinates(d,uv[:,::-1].T,order=1,mode='constant',cval=np.nan) for d in field],1).reshape(4,4,2)
    now=refxy+interp(fwd,refxy);back=now+interp(bwd,now)
    valid=refvis&curvis&(np.linalg.norm(back-refxy,axis=2)<=1.5)&(np.linalg.norm(now-curxy,axis=2)<=4)
    return now,valid


def unpack(p):
    h=p['heat'].float()
    peak,idx=h.flatten(2).max(2)
    q=local_dsnt(h,torch.stack((idx%h.shape[-1],idx//h.shape[-1]),2))*4+1.5
    vis=(p['visibility']>=0)&(peak>=0)
    mask=torch.nn.functional.interpolate(p['mask'].float(),size=(4*h.shape[-2],4*h.shape[-1]),mode='bilinear',align_corners=False)[0].argmax(0)
    return q[0].reshape(4,4,2).cpu().numpy(),vis[0].reshape(4,4).cpu().numpy(),mask.cpu().numpy()


def reference(p,z,k):
    xy,vis,mask=unpack(p)
    xyz=lift(mask,z,xy,k,vis)
    return xy,vis,xyz


def measure(ref,p,z,k):
    xy,vis,mask=unpack(p)
    now,good=track(ref[0],xy,p['forward'][0].float().cpu().numpy(),p['backward'][0].float().cpu().numpy(),ref[1],vis)
    return decide(ref[2],lift(mask,z,now,k,good))
