"""Six subpixel work stations; keep v3.1 aperture, material chart and one-way optical vetoes."""
import numpy as np

import s1b_reader_v3_1 as previous
from s1b_planes_v4 import planes
from slit_lip_track_net_v4 import STATIONS_V4


def seed_chart(pred,mask,z,k):
    rows = STATIONS_V4
    xy,ok = previous.peaks(pred,True)
    src = xy[3:].reshape(-1,2,2).astype('f4')
    scale = float(k[0])/457.2
    r = max(1,round(scale))
    paired = ok[3:].reshape(-1,2).all(1)&previous.paired_banks(mask,src,r)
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
    okseg = np.array([step@(centres[ids[-1]]-centres[0])>0 and previous.observed(mask,src[i],src[j],r)
                      for step,i,j in zip(steps,ids,ids[1:])])
    if z is not None:
        pitch = np.linalg.norm(np.diff(ref3[ids].mean(1),axis=0),axis=1)/spans
        okseg &= (pitch>=.7*previous.REST_M)&(pitch<=1.3*previous.REST_M)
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


def measure(chart,reason,pred,z,k):
    mask = pred['mask'][0].argmax(0).cpu().numpy()
    apex,veto = previous.aperture(pred,mask,z,k,True)
    out = dict(s_m=None,reason=reason,aperture_supported=apex is not None,aperture_reason=veto,chord_deficit_m={})
    if chart is None:
        return out
    src,paired,valid,ref3 = chart
    dst = src+previous.old.v1._flow_at(pred['forward'],src)
    inside = np.isfinite(dst).all(-1)&(dst>=0).all(-1)&(dst<previous.old.data.SIZE-1).all(-1)
    dst = np.where(inside[...,None],dst,0.)
    cycle = np.linalg.norm(dst+previous.old.v1._flow_at(pred['backward'],dst)-src,axis=-1)
    scale = float(k[0])/457.2
    r = max(1,round(scale))
    keep = paired&(inside&(cycle<=1.5)).all(1)&previous.paired_banks(mask,dst,r)
    cur3 = None if z is None else planes(mask,z,dst,k,keep)
    if cur3 is not None:
        for i in np.flatnonzero(keep):
            if np.isfinite([ref3[i],cur3[i]]).all():
                out['chord_deficit_m'][str(STATIONS_V4[i])] = float(np.linalg.norm(ref3[i,0]-ref3[i,1])-
                                                                     np.linalg.norm(cur3[i,0]-cur3[i,1]))
    if apex is None:
        return dict(out,reason=veto)
    choice = previous.locate(apex,dst.mean(1),keep,valid,STATIONS_V4,scale,cur3,
                    lambda i,j:j>i+1 or previous.observed(mask,dst[i],dst[j],r))
    if choice is None:
        return dict(out,reason='outside_observed_work_segment')
    _,extended,length,i,j = choice
    return dict(out,reason=None,s_m=length,station_pair=[STATIONS_V4[i],STATIONS_V4[j]],bridged=j>i+1,extended=extended)
