"""Native RGB-D station geometry. Work-chart evidence never relaxes a READ certificate."""
from types import SimpleNamespace

import numpy as np
from scipy import ndimage
import torch

import s1b_reader_v4_1 as geometry
from markerless_stage1_data import image_channels
from m5_v3_perception import WorkChart
from s2u3a_detector_world_b import bind
from s2u3b_slit_reader_v5 import ROWS,_sample
from s2u3b1_planes import bank_neighborhoods,planes_with_quality
from s2u3b1_scale import Optical

_aperture=bind(geometry.aperture,optical=SimpleNamespace(**(vars(geometry.optical)|
    {'peaks':lambda pred,subpixel:pred})))


def strict_slit_math():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True


def forward(net,items,events=None):
    """One optical forward for one or two pairs. Offsets are [all refs, all current]."""
    b=len(items);assert b in (1,2)
    x=torch.from_numpy(np.stack([image_channels(im,z) for _,im,z,_ in items])).cuda().contiguous(memory_format=torch.channels_last)
    ref=torch.cat([x[i:i+1] if t[0] is None else t[0] for i,t in enumerate(items)]) if b>1 else (x if items[0][0] is None else items[0][0])
    k=torch.from_numpy(np.stack([r[3] for r in items])).cuda()
    if events is not None:e0,e1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);e0.record()
    p=net(ref,x,k)
    if events is not None:e1.record();events.append((e0,e1))
    return x,p


def decode(p):
    h=p['heat'].float();b,n,H,W=h.shape;hs=h.flatten(0,1);ix=hs.flatten(1).argmax(1)
    dx=torch.arange(-2,3,device=h.device);dy,dx=torch.meshgrid(dx,dx,indexing='ij')
    xx=(ix%W)[:,None]+dx.flatten();yy=(ix//W)[:,None]+dy.flatten()
    logits=hs[torch.arange(b*n,device=h.device)[:,None],yy.clamp(0,H-1),xx.clamp(0,W-1)]
    prob=logits.masked_fill((xx<0)|(xx>=W)|(yy<0)|(yy>=H),-torch.inf).softmax(1)
    xy=torch.stack(((prob*xx).sum(1),(prob*yy).sum(1)),-1).reshape(b,n,2)
    peak=h.flatten(2).amax(2);visible=(p['visibility']>0)&(peak>0)
    ent=-(prob*prob.clamp_min(1e-30).log()).sum(1).reshape(b,n)
    info=torch.cat((xy.flatten(1),visible.float(),peak[:,:3].sigmoid(),ent[:,:3],p['origin'][:b],p['origin'][b:]),1).cpu().numpy()
    rasters=torch.cat((p['mask'].argmax(1,keepdim=True).float(),p['forward'],p['backward']),1).cpu().numpy()
    for inf,r in zip(info,rasters):
        yield (inf[:2*n].reshape(n,2),inf[2*n:3*n].astype(bool),inf[3*n:3*n+6].tolist(),
               inf[-4:-2].astype(int),inf[-2:].astype(int),r[0].astype(np.uint8),r[1:3],r[3:])


def make_chart(pairs,valid,mm):
    if mm is None or not np.isfinite(mm) or not 0<=mm<=10.5:return None
    ids=np.flatnonzero(valid);rows=ROWS[ids]
    if len(ids)<3 or rows[-1]!=10 or mm<rows[0]:return None
    a=pairs[ids];mid=a.mean(1);axis=mid[-1]-mid[0];norm=np.linalg.norm(axis)
    if norm<1e-6:return None
    d=axis/norm
    if np.any(np.diff(mid@d)<=0):return None
    def at(s):
        j=int(np.clip(np.searchsorted(rows,s),1,len(rows)-1));f=(s-rows[j-1])/(rows[j]-rows[j-1])
        if not 0<=f<=(1.08 if rows[j]==10 else 1.):return None
        return a[j-1]+f*(a[j]-a[j-1])
    front=at(mm);aim=at(9.)
    if front is None or aim is None:return None
    opening=front[1]-front[0];opening-=d*(opening@d);norm=np.linalg.norm(opening)
    if norm<1e-6:return None
    return WorkChart(int(np.floor(mm+.5)),front.mean(0),d,opening/norm,aim.mean(0),mid[-1])


def project(target,ids,uv,centres,supported,scale,apex=None):
    choices=[]
    for i,j in zip(ids,ids[1:]):
        if not supported(i,j):continue
        axis=uv[j]-uv[i];norm=axis@axis
        if norm<.25:continue
        if apex is not None and (target-apex)@axis/np.sqrt(norm)<-1.5*scale:continue
        f=float((target-uv[i])@axis/norm)
        lateral=float(np.linalg.norm(target-uv[i]-f*axis))
        if not 0<=f<=(1.08 if ROWS[j]==10 else 1.) or lateral>3.5*scale:continue
        z0,z1=centres[[i,j],2];den=(1-f)/z0+f/z1
        if den<=0:continue
        mm=float(ROWS[i]+(f/z1)/den*(ROWS[j]-ROWS[i]))
        if 0<=mm<=10.5:choices.append((lateral,mm))
    return min(choices,default=None)


def read_geometry(decoded,z,k,*,work=False,prior=None,bias=False):
    xy,vis,heat,off0,off,mask,fwd,bwd=decoded;ox,oy=off;size=len(mask)
    depth=z[oy:oy+size,ox:ox+size];K=k.copy();K[2:]-=off
    pts=xy[3:].reshape(6,2,2)
    back=_sample(bwd,pts);cycle=np.linalg.norm(_sample(fwd,pts+back+(off-off0))+back,axis=-1)
    r=max(1,round(K[0]/457.2));scale=float(K[0])/457.2
    valid=(vis[3:].reshape(6,2)&(cycle<=1.5)).all(1)&geometry.optical.paired_banks(mask,pts,r)
    lifted,quality=planes_with_quality(mask,depth,pts,K,valid)
    valid &= np.isfinite(lifted).all((1,2));ids=np.flatnonzero(valid);centres=lifted.mean(1)
    with np.errstate(invalid='ignore',divide='ignore'):uv=K[2:]-K[:2]*centres[:,:2]/centres[:,2,None]
    out=dict(mm=None,apex_mm=None,reason='missing_bilateral_entry_or_scale',uncut=False,chart=None,chart_route=None,optical=None)
    if len(ids)<3 or (not work and ids[0]>1):return out
    masks=bank_neighborhoods(mask,r);memo={}
    def supported(i,j):
        if (i,j) not in memo:
            good=True
            for b in (0,1):
                a,t=pts[i,b],pts[j,b];xx,yy=np.rint(np.linspace(a,t,1+int(np.ceil(np.linalg.norm(a-t))))).astype(int).T
                good &= bool(masks[b,yy,xx].all())
            memo[i,j]=good
        return memo[i,j]
    offset=geometry.optical.offsets
    frontier=xy[:2].mean(0);gap=float(np.linalg.norm(frontier-xy[2]))
    lips=vis[:2].all() and all(len(offset(mask==b+2,xy[b],4.5*scale)) for b in (0,1))
    if work and valid[-1]:
        loc=project(frontier,ids,uv,centres,supported,scale) if lips else None
        for mm,route in ((loc[1] if loc else None,'direct_lips'),(prior,'fresh_optical_review')):
            chart=make_chart(lifted,valid,mm)
            if chart is not None:out.update(chart=chart,chart_route=route);break
    if ids[0]>1:return out
    apex,reason=_aperture((xy,vis),np.where(mask==5,6,mask),depth,K)
    if apex is None:
        out['reason']=reason
        if reason=='no_aperture' and valid[:3].all() and all(supported(i,i+1) for i in (0,1)):
            for i in (0,1):
                f=np.linspace(0,1,1+max(2,int(np.ceil(np.linalg.norm(uv[i+1]-uv[i])))))[:,None]
                q=centres[i]*(1-f)+centres[i+1]*f
                xx,yy=np.rint(K[2:]-K[:2]*q[:,:2]/q[:,2,None]).astype(int).T
                if not ((xx>=0)&(xx<size)&(yy>=0)&(yy<size)).all():return out
                if not (np.isin(mask[yy,xx],(0,2,3))&(abs(depth[yy,xx]-q[:,2])<=.002)).all():return out
            out.update(uncut=True,reason='intact_bilateral')
            if work:
                chart=make_chart(lifted,valid,0.)
                if chart is not None:out.update(chart=chart,chart_route='intact')
        return out
    cc,_=ndimage.label(mask==1,structure=np.ones((3,3),int))
    def components(p):
        pos=offset(mask==1,p,3.5*scale)
        return set(cc[pos[:,1],pos[:,0]]) if len(pos) else set()
    common=set.intersection(*(components(p) for p in (uv[ids[0]],*xy[:3])))
    if not common:return dict(out,reason='no_continuous_entry_to_apex')
    if bias:
        loc=project(apex,ids,uv,centres,supported,scale)
        if loc and (loc[1]<8 or valid[-1]):out['apex_mm']=loc[1]
    if not lips or gap>6*scale:return dict(out,reason='unsupported_frontier')
    loc=project(frontier,ids,uv,centres,supported,scale,apex)
    if loc is None:return dict(out,reason='frontier_not_bracketed_in_3d')
    lateral,mm=loc
    if mm>=8 and not valid[-1]:return dict(out,reason='missing_distal_planes')
    if quality is None:return dict(out,reason='invalid_plane_statistics')
    banks=lifted[valid,:,2];opt=Optical(*heat,float(np.median(cycle[valid])),float(np.max(cycle[valid])),
        *quality,int(np.isin(cc,list(common)).sum()),float(np.median(abs(banks[:,0]-banks[:,1]))*1000),
        lateral,int(valid.sum()),bool(valid[-1]),gap)
    if work:
        chart=make_chart(lifted,valid,mm)
        if chart is not None:out.update(chart=chart,chart_route='verified_frontier')
    return dict(out,mm=mm,reason=None,optical=opt)


def paired(net,items,events=None,*,work=False,prior=None,bias=False):
    x,p=forward(net,items,events)
    return [(x[i:i+1],read_geometry(d,z,k,work=work,prior=prior,bias=bias))
        for i,(d,(_,_,z,k)) in enumerate(zip(decode(p),items,strict=True))]
