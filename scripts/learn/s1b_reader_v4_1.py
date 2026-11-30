"""Frozen TrackerV4 readout: split optical chart support from measurable stereo intervals."""
import numpy as np
from scipy import ndimage

import s1b_reader_v3_1 as optical
import s1b_reader_v4 as frozen
from s1b_planes_v4 import planes
from slit_lip_track_net_v4 import STATIONS_V4


def stereo_segments(ref3,paired):
    rows = np.asarray(STATIONS_V4)
    ids = np.flatnonzero(paired & np.isfinite(ref3).all((1,2)))
    if len(ids)<3 or ids[0]!=0:
        return None
    # Use the longest available work-corridor baseline, never the compressed 8->10 tail.
    long = ids[(rows[ids]>=4)&(rows[ids]<=8)]
    if not len(long):
        return None
    centres = ref3.mean(1)
    j = long[-1]
    pitch = np.linalg.norm(centres[j]-centres[0])/rows[j]
    if not .65*optical.REST_M<=pitch<=1.35*optical.REST_M:
        return None
    valid = np.zeros(len(rows)-1,bool)
    for i,j in zip(ids,ids[1:]):
        span = rows[j]-rows[i]
        pitch = np.linalg.norm(centres[j]-centres[i])/span
        lo,hi = (.50,1.50) if span==2 else (.65,1.35)
        valid[i:j] = lo*optical.REST_M<=pitch<=hi*optical.REST_M
    return valid


def seed_chart(pred,mask,z,k):
    if z is None:
        return frozen.seed_chart(pred,mask,None,k)
    xy,seen = optical.peaks(pred,True)
    src = xy[3:].reshape(-1,2,2).astype('f4')
    scale = float(k[0])/457.2
    r = max(1,round(scale))
    paired = seen[3:].reshape(-1,2).all(1)&optical.paired_banks(mask,src,r)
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
    ref3 = planes(mask,z,src,k,paired)
    valid = stereo_segments(ref3,paired)
    if valid is None:
        return None,'missing_entry_or_scale'
    for i,j in zip(ids,ids[1:]):
        valid[i:j] &= ((centres[j]-centres[i])@(centres[ids[-1]]-centres[0])>0 and
                       optical.observed(mask,src[i],src[j],r))
    return (src,paired,valid,ref3),None


def bank_level(z,bank,p,scale):
    for radius in (round(6*scale),round(10*scale)):
        loc = optical.offsets(bank,p,radius)
        ds = z[loc[:,1],loc[:,0]]
        ds = ds[np.isfinite(ds)&(ds>0)]
        if len(ds)>=3:
            return float(np.median(ds))
    return None


def aperture(pred,mask,z,k):
    if z is None:
        return optical.aperture(pred,mask,None,k,True)
    scale = float(k[0])/457.2
    cc,n = ndimage.label(mask==1)
    if not n:
        return None,'no_aperture'
    sizes = np.bincount(cc.ravel())
    sizes[0] = 0
    if sizes.max()<2:
        return None,'no_aperture'
    xy,vis = optical.peaks(pred,True)
    if not vis[:3].all():
        return None,'invisible_lips_or_apex'
    lips,apex = xy[:2],xy[2]
    ids = set()
    for p in xy[:3]:
        near = optical.offsets(sizes[cc]>=2,p,3.5*scale)
        if not len(near):
            return None,'heatmap_gap_mismatch'
        ids.update(cc[near[:,1],near[:,0]].tolist())
    local = optical.offsets(np.isin(cc,list(ids)),apex,6*scale)
    allowed = np.isin(mask,[2,3,5])
    banks = [mask==b for b in (2,3)]
    levels = []
    for bank,p in zip(banks,lips):
        if not len(optical.offsets(allowed,p,round(2.5*scale))) or not len(optical.offsets(bank,p,round(4.5*scale))):
            return None,'heatmap_lip_bank_mismatch'
        level = bank_level(z,bank,p,scale)
        if level is None:
            return None,'missing_bank_depth'
        levels.append(level)
    for p in local:
        a,b = [optical.offsets(m,p,round(6*scale))-p for m in banks]
        if len(a) and len(b) and (a@b.T<0).any():
            break
    else:
        return None,'no_opposing_banks'
    ds = z[local[:,1],local[:,0]]
    if np.any(ds[np.isfinite(ds)&(ds>0)]<=max(levels)+.002):
        return None,'flush_or_foreground_veto'
    return apex,None


def locate(apex,centres,keep,valid,scale,cur3,admissible):
    ids = np.flatnonzero(keep if cur3 is None else keep & np.isfinite(cur3).all((1,2)))
    choices = []
    for i,j in zip(ids,ids[1:]):
        if not valid[i:j].all() or not admissible(i,j):
            continue
        a,b = centres[[i,j]]
        axis = b-a
        if axis@axis<.25:
            continue
        f = float((apex-a)@axis/(axis@axis))
        dist = float(np.linalg.norm(apex-(a+f*axis)))
        ext = f>1
        if f<0 or dist>3.5*scale or (ext and (j!=ids[-1] or STATIONS_V4[j]<9)):
            continue
        if cur3 is not None:
            z0,z1 = cur3[[i,j],:,2].mean(1)
            if min(z0,z1)<=0:
                continue
            den = (1-f)/z0+f/z1
            if den<=0:
                continue
            f = (f/z1)/den
        row = STATIONS_V4[i]+f*(STATIONS_V4[j]-STATIONS_V4[i])
        if 0<=row<=10.5:
            choices.append((dist,ext,float(row*.001),int(i),int(j)))
    return min(choices,default=None)


def measure(chart,reason,pred,z,k):
    mask = pred['mask'][0].argmax(0).cpu().numpy()
    apex,veto = aperture(pred,mask,z,k)
    out = dict(s_m=None,reason=reason,aperture_supported=apex is not None,aperture_reason=veto,chord_deficit_m={})
    if chart is None:
        return out
    src,paired,valid,ref3 = chart
    dst = src+optical.old.v1._flow_at(pred['forward'],src)
    inside = np.isfinite(dst).all(-1)&(dst>=0).all(-1)&(dst<optical.old.data.SIZE-1).all(-1)
    dst = np.where(inside[...,None],dst,0.)
    cycle = np.linalg.norm(dst+optical.old.v1._flow_at(pred['backward'],dst)-src,axis=-1)
    scale = float(k[0])/457.2
    r = max(1,round(scale))
    keep = paired&(inside&(cycle<=1.5)).all(1)&optical.paired_banks(mask,dst,r)
    cur3 = None if z is None else planes(mask,z,dst,k,keep)
    if cur3 is not None:
        for i in np.flatnonzero(keep):
            if np.isfinite([ref3[i],cur3[i]]).all():
                out['chord_deficit_m'][str(STATIONS_V4[i])] = float(np.linalg.norm(ref3[i,0]-ref3[i,1])-
                                                                     np.linalg.norm(cur3[i,0]-cur3[i,1]))
    if apex is None:
        return dict(out,reason=veto)
    choice = locate(apex,dst.mean(1),keep,valid,scale,cur3,
                    lambda i,j:j>i+1 or optical.observed(mask,dst[i],dst[j],r))
    if choice is None:
        return dict(out,reason='outside_observed_work_segment')
    _,extended,length,i,j = choice
    return dict(out,reason=None,s_m=length,station_pair=[STATIONS_V4[i],STATIONS_V4[j]],bridged=j>i+1,extended=extended)
