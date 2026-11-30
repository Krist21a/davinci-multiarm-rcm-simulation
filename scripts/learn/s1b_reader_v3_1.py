"""Focal-length-aware slit evidence and bounded interpolation of tracked material stations."""
import numpy as np
from scipy import ndimage

from s1b_reader_v3 import REST_M, STATIONS_V3, old, planes
from stage1_errata_v1_2 import local_peaks


def peaks(pred,subpixel):
    xy,ok = old.peaks(pred)
    return (local_peaks(pred['heat'][0]) if subpixel else xy),ok


def offsets(mask,p,r):
    x,y = p
    x0,y0 = np.maximum(0,np.floor(p-r).astype(int))
    x1,y1 = np.ceil(p+r).astype(int)+1
    yy,xx = np.where(mask[y0:y1,x0:x1])
    xy = np.column_stack((xx+x0,yy+y0))
    return xy[np.sum((xy-p)**2,axis=1)<=r*r]


def aperture(pred,mask,z,k,subpixel=False):
    scale = float(k[0])/457.2
    tol = 3.5*scale
    cc,n = ndimage.label(mask==1)
    if not n:
        return None,'no_aperture'
    counts = np.bincount(cc.ravel())
    counts[0] = 0
    if counts.max()<2:
        return None,'no_aperture'
    xy,vis = peaks(pred,subpixel)
    lips,apex = xy[:2],xy[2]
    if not vis[:3].all():
        return None,'invisible_lips_or_apex'
    ids = set()
    valid = counts[cc]>=2
    for p in xy[:3]:
        near = offsets(valid,p,tol)
        if not len(near):
            return None,'heatmap_gap_mismatch'
        ids.update(cc[near[:,1],near[:,0]].tolist())
    local = offsets(np.isin(cc,list(ids)),apex,6*scale)
    allowed = np.isin(mask,[2,3,5])
    radius = round(6*scale)
    levels = []
    for bank,p in zip((2,3),lips):
        m = mask==bank
        if not len(offsets(allowed,p,round(2.5*scale))) or not len(offsets(m,p,round(4.5*scale))):
            return None,'heatmap_lip_bank_mismatch'
        if z is not None:
            loc = offsets(m,p,radius)
            ds = z[loc[:,1],loc[:,0]]
            ds = ds[np.isfinite(ds)&(ds>0)]
            if len(ds)<3:
                return None,'missing_bank_depth'
            levels.append(float(np.median(ds)))
    banks = [mask==b for b in (2,3)]
    for p in local:
        a,b = [offsets(m,p,radius)-p for m in banks]
        if len(a) and len(b) and (a@b.T<0).any():
            break
    else:
        return None,'no_opposing_banks'
    if z is not None:
        ds = z[local[:,1],local[:,0]]
        if np.any(ds[np.isfinite(ds)&(ds>0)]<=max(levels)+.002):
            return None,'flush_or_foreground_veto'
    return apex,None


def paired_banks(mask,src,r):
    banks = [mask==b for b in (2,3)]
    return np.array([all(old.near_mask(m,p,r) for m,p in zip(banks,row)) for row in src])


def observed(mask,a,b,radius):
    for bank,p,q in zip((2,3),a,b):
        m = mask==bank
        if not all(old.near_mask(m,pt,radius) for pt in np.linspace(p,q,1+int(np.ceil(np.linalg.norm(q-p))))):
            return False
    return True


def seed_chart(pred,mask,z,k,rows=STATIONS_V3,subpixel=False):
    xy,ok = peaks(pred,subpixel)
    src = xy[3:].reshape(-1,2,2).astype('f4')
    scale = float(k[0])/457.2
    r = max(1,round(scale))
    paired = ok[3:].reshape(-1,2).all(1)&paired_banks(mask,src,r)
    ids = np.flatnonzero(paired)
    if not paired[0] or len(ids)<3:
        return None,'missing_entry_or_scale'
    centres = src.mean(1)
    tool = np.column_stack(np.where(mask==4))[:,::-1]
    if not len(tool):
        return None,'no_entry_tool'
    first,last = (np.linalg.norm(tool-centres[j],axis=1).min() for j in (0,ids[-1]))
    if first+2*scale>=last or first>max(4*scale,np.linalg.norm(src[0,0]-src[0,1])):
        return None,'ambiguous_tool_entry'
    ref3 = None if z is None else planes(mask,z,src,k,paired)
    steps = np.diff(centres[ids],axis=0)
    spans = np.diff(np.array(rows)[ids])
    slopes = np.linalg.norm(steps,axis=1)/spans
    okseg = np.array([step@(centres[ids[-1]]-centres[0])>0 and observed(mask,src[i],src[j],r)
                      for step,i,j in zip(steps,ids,ids[1:])])
    if ref3 is not None:
        pitch = np.linalg.norm(np.diff(ref3[ids].mean(1),axis=0),axis=1)/spans
        okseg &= (pitch>=.7*REST_M)&(pitch<=1.3*REST_M)
    else:
        good = np.zeros_like(okseg)
        for i in range(len(okseg)-1):
            if (okseg[i:i+2].all() and steps[i]@steps[i+1]>0 and
                    max(slopes[i:i+2])<=2*min(slopes[i:i+2])):
                good[i:i+2] = True
        okseg = good
    valid = np.zeros(len(src)-1,bool)
    for v,i,j in zip(okseg,ids,ids[1:]):
        valid[i:j] = v
    return (src,paired,valid,ref3),None


def locate(apex,centres,keep,valid,rows,scale,cur3=None,admissible=None):
    ids = np.flatnonzero(keep)
    choices = []
    for i,j in zip(ids,ids[1:]):
        if not valid[i:j].all() or (admissible is not None and not admissible(i,j)):
            continue
        a,b = centres[[i,j]]
        axis = b-a
        if axis@axis<.25:
            continue
        f = float((apex-a)@axis/(axis@axis))
        dist = float(np.linalg.norm(apex-(a+f*axis)))
        extrapolated = f>1
        if f<0 or dist>3.5*scale or (extrapolated and (j!=ids[-1] or rows[j]<9)):
            continue
        if cur3 is not None:
            z0,z1 = cur3[[i,j],:,2].mean(1)
            if not np.isfinite([z0,z1]).all() or min(z0,z1)<=0:
                continue
            den = (1-f)/z0+f/z1
            if den<=0:
                continue
            f = (f/z1)/den
        row = rows[i]+f*(rows[j]-rows[i])
        if 0<=row<=12.5:
            choices.append((dist,extrapolated,float(row*.001),int(i),int(j)))
    return min(choices,default=None)


def measure(chart,reason,pred,z,k,rows=STATIONS_V3,subpixel=False):
    mask = pred['mask'][0].argmax(0).cpu().numpy()
    apex,veto = aperture(pred,mask,z,k,subpixel)
    out = dict(s_m=None,reason=reason,aperture_supported=apex is not None,aperture_reason=veto,chord_deficit_m={})
    if chart is None:
        return out
    src,paired,valid,ref3 = chart
    dst = src+old.v1._flow_at(pred['forward'],src)
    inside = np.isfinite(dst).all(-1)&(dst>=0).all(-1)&(dst<old.data.SIZE-1).all(-1)
    dst = np.where(inside[...,None],dst,0.)
    cycle = np.linalg.norm(dst+old.v1._flow_at(pred['backward'],dst)-src,axis=-1)
    scale = float(k[0])/457.2
    r = max(1,round(scale))
    keep = paired&(inside&(cycle<=1.5)).all(1)&paired_banks(mask,dst,r)
    cur3 = None if z is None else planes(mask,z,dst,k,keep)
    if cur3 is not None:
        for i in np.flatnonzero(keep):
            if np.isfinite([ref3[i],cur3[i]]).all():
                out['chord_deficit_m'][str(rows[i])] = float(np.linalg.norm(ref3[i,0]-ref3[i,1])-
                                                             np.linalg.norm(cur3[i,0]-cur3[i,1]))
    if apex is None:
        return dict(out,reason=veto)
    choice = locate(apex,dst.mean(1),keep,valid,rows,scale,cur3,
                    lambda i,j:j>i+1 or observed(mask,dst[i],dst[j],r))
    if choice is None:
        return dict(out,reason='outside_observed_work_segment')
    _,extended,length,i,j = choice
    return dict(out,reason=None,s_m=length,station_pair=[rows[i],rows[j]],bridged=j>i+1,extended=extended)
