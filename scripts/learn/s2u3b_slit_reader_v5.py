"""Read a single native optical tile in current camera coordinates. No episode inputs."""
import numpy as np
from scipy import ndimage
import torch

from s1b_planes_v4 import planes
import s1b_reader_v4_1 as geometry
from s2u3a_inference_v1 import chw,timed_forward
from s2u3b_uncertainty_conformal_v5 import Optical
from s2u3b_work_geometry import make_chart

ROWS=np.arange(0,11,2)


def _sample(field,xy):
    return np.stack([ndimage.map_coordinates(f,xy.reshape(-1,2).T[::-1],order=1,mode='constant',cval=np.nan)
                     for f in field],-1).reshape(xy.shape)


def _plane_quality(mask,z,xy,k,valid):
    residual=[];fractions=[]
    for b in (0,1):
        bank=ndimage.binary_erosion(mask==b+2)
        for j in np.flatnonzero(valid):
            p=xy[j,b];pix=geometry.optical.offsets(bank,p,max(1,round(6*k[0]/457.2)))
            ds=z[pix[:,1],pix[:,0]];sel=np.isfinite(ds)&(ds>0);ds=ds[sel];pix=pix[sel]
            near=abs(ds-np.median(ds))<=.003
            if near.sum()<5:continue
            A=np.column_stack((pix-p,np.ones(len(ds))));coef=np.linalg.lstsq(A[near],1/ds[near],rcond=None)[0]
            inv=A@coef
            if (inv<=0).any():continue
            e=ds-1/inv;centre=np.median(e[near]);mad=np.median(abs(e[near]-centre))
            keep=near&(abs(e-centre)<=max(.0001,min(.003,3*1.4826*mad)))
            if keep.sum()>=5:
                residual.append(float(np.median(abs(e[keep])))*1000);fractions.append(keep.mean())
    return (float(np.median(residual)),float(np.mean(fractions))) if residual else None


def _heat_quality(h):
    peaks=[];entropy=[]
    for a in h[:3]:
        y,x=np.unravel_index(a.argmax(),a.shape)
        z=a[max(0,y-2):y+3,max(0,x-2):x+3].ravel().astype(float)
        p=np.exp(z-z.max());p/=p.sum()
        peaks.append(float(1/(1+np.exp(-np.clip(a[y,x],-60,60)))))
        entropy.append(float(-(p*np.log(np.maximum(p,1e-30))).sum()))
    return peaks+entropy


def reader(net,reference,rgb,z,k,events=None):
    x=chw(rgb,z);ref=x if reference is None else reference
    pred=timed_forward(net,(ref,x,torch.from_numpy(k)[None].cuda()),events)
    off0,off=pred['origin'].cpu().numpy();ox,oy=off;size=net.size
    depth=z[oy:oy+size,ox:ox+size];K=k.copy();K[2:]-=off
    mask=pred['mask'][0].argmax(0).cpu().numpy()
    xy,vis=geometry.optical.peaks(pred,True);pts=xy[3:].reshape(6,2,2)
    back=_sample(pred['backward'][0].float().cpu().numpy(),pts)
    forward=_sample(pred['forward'][0].float().cpu().numpy(),pts+back+(off-off0))
    cycle=np.linalg.norm(forward+back,axis=-1)
    r=max(1,round(K[0]/457.2));scale=float(K[0])/457.2
    valid=(vis[3:].reshape(6,2)&(cycle<=1.5)).all(1)&geometry.optical.paired_banks(mask,pts,r)
    lifted=planes(mask,depth,pts,K,valid);valid &= np.isfinite(lifted).all((1,2))
    centres=lifted.mean(1)
    with np.errstate(invalid='ignore',divide='ignore'):
        uv=K[2:]-K[:2]*centres[:,:2]/centres[:,2,None]
    out=dict(mm=None,reason='missing_bilateral_entry_or_scale',uncut=False,chart=None,optical=None)
    if not valid[0] or valid.sum()<3:return ref,out
    # Stage 1's class 5 was intact material. Here it denotes actual foreground, not a bank.
    safe=np.where(mask==5,6,mask)
    apex,reason=geometry.aperture(pred,safe,depth,K)
    dist=[ndimage.distance_transform_edt(mask!=b) for b in (2,3)]
    def supported_segment(i,j):
        for b in range(2):
            a,t=pts[i,b],pts[j,b];samples=np.linspace(a,t,1+int(np.ceil(np.linalg.norm(a-t))))
            xx,yy=np.rint(samples).astype(int).T
            if np.any(dist[b][yy,xx]>np.sqrt(2)*r):return False
        return True
    if apex is None:
        out['reason']=reason
        if reason=='no_aperture' and valid[:3].all() and all(supported_segment(i,i+1) for i in (0,1)):
            # Require positive sheet-depth evidence along the centre, not just missing slit pixels.
            good=True
            for i in (0,1):
                for f in np.linspace(0,1,1+max(2,int(np.ceil(np.linalg.norm(uv[i+1]-uv[i]))))):
                    q=centres[i]*(1-f)+centres[i+1]*f
                    xx,yy=np.rint(K[2:]-K[:2]*q[:2]/q[2]).astype(int)
                    if not (0<=xx<size and 0<=yy<size and mask[yy,xx] in (0,2,3) and abs(depth[yy,xx]-q[2])<=.002):
                        good=False;break
            if good:out.update(uncut=True,reason='intact_bilateral',chart=make_chart(lifted,0.))
        return ref,out
    cc,_=ndimage.label(mask==1,structure=np.ones((3,3),int))
    def components(p,radius):
        pos=geometry.optical.offsets(mask==1,p,radius)
        return set(cc[pos[:,1],pos[:,0]]) if len(pos) else set()
    common=set.intersection(*(components(p,3.5*scale) for p in (uv[0],*xy[:3])))
    if not common:return ref,dict(out,reason='no_continuous_entry_to_apex')
    ids=np.flatnonzero(valid)
    candidates=[]
    for i,j in zip(ids,ids[1:]):
        if not supported_segment(i,j):continue
        axis=uv[j]-uv[i];norm=axis@axis
        if norm<.25:continue
        f=float((apex-uv[i])@axis/norm)
        lateral=float(np.linalg.norm(apex-uv[i]-f*axis))
        if not 0<=f<=1 or lateral>3.5*scale:continue
        z0,z1=centres[[i,j],2]
        t=(f/z1)/((1-f)/z0+f/z1)
        candidates.append((lateral,float(ROWS[i]+t*(ROWS[j]-ROWS[i]))))
    if not candidates:return ref,dict(out,reason='apex_not_bracketed_in_3d')
    lateral,mm=min(candidates)
    if mm>=8 and not valid[-1]:return ref,dict(out,reason='missing_distal_planes')
    quality=_plane_quality(mask,depth,pts,K,valid)
    if quality is None:return ref,dict(out,reason='invalid_plane_statistics')
    banks=lifted[valid,:,2];opt=Optical(*_heat_quality(pred['heat'][0].float().cpu().numpy()),
        float(np.median(cycle[valid])),float(np.max(cycle[valid])),*quality,int(np.isin(cc,list(common)).sum()),
        float(np.median(abs(banks[:,0]-banks[:,1]))*1000),lateral,int(valid.sum()),bool(valid[-1]))
    return ref,dict(mm=mm,reason=None,uncut=False,chart=make_chart(lifted,mm),optical=opt)
