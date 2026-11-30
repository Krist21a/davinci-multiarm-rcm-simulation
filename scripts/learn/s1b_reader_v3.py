"""Work-corridor chart and one-way optical veto on decoded sensors only."""
from itertools import combinations

import numpy as np
from scipy import ndimage

import calibrate_conformal_stage1_v2 as old
from slit_lip_track_net_v3 import STATIONS_V3
from stage1_diag_v2_optics import bracket

REST_M = .00092


def planes(mask,z,xy,k,valid):
    result = np.full(xy.shape[:-1]+(3,),np.nan)
    for bank in range(2):
        interior = ndimage.binary_erosion(mask==bank+2)
        for i in np.flatnonzero(valid):
            p = xy[i,bank]
            x,y = np.rint(p).astype(int)
            x0,y0 = max(0,x-6),max(0,y-6)
            sub = np.s_[y0:y+7,x0:x+7]
            d = z[sub]
            yy,xx = np.mgrid[y0:y0+d.shape[0],x0:x0+d.shape[1]]
            ok = interior[sub]&(d>0)&np.isfinite(d)&((xx-x)**2+(yy-y)**2<=36)
            if ok.sum()<3:
                continue
            A = np.column_stack(((xx[ok]-p[0])/k[0],(yy[ok]-p[1])/k[1],np.ones(ok.sum())))
            beta,_,rank,_ = np.linalg.lstsq(A,1/d[ok].astype(float),rcond=None)
            if rank==3 and np.isfinite(beta[2]) and beta[2]>0:
                result[i,bank] = np.r_[(k[2:]-p)/k[:2],1.]/beta[2]
    return result


def seed_chart_v3(pred,mask,z,k):
    xy,ok = old.peaks(pred)
    src = xy[3:].reshape(-1,2,2).astype('f4')
    paired = ok[3:].reshape(-1,2).all(1)&np.array([all(old.near_mask(mask==b,p,1)
           for b,p in zip((2,3),row)) for row in src])
    if not paired[0] or paired.sum()<3:
        return None,'missing_entry_or_scale'
    ids = np.flatnonzero(paired)
    centres = src.mean(1)
    tool = np.column_stack(np.where(mask==4))[:,::-1]
    if len(tool)==0:
        return None,'no_entry_tool'
    near,far = [np.linalg.norm(tool-centres[j],axis=1).min() for j in (0,ids[-1])]
    if near+2>=far or near>max(4.,np.linalg.norm(src[0,0]-src[0,1])):
        return None,'ambiguous_tool_entry'
    ref3 = None if z is None else planes(mask,z,src,k,paired)
    intervals = np.zeros(len(src)-1,bool)
    axis = centres[ids[-1]]-centres[0]
    steps = np.diff(centres,axis=0)
    dr = np.diff(STATIONS_V3)
    scales = np.linalg.norm(steps,axis=1)/dr
    for i in range(len(intervals)):
        if not (paired[i:i+2].all() and steps[i]@axis>0 and old.observed_interval(mask,src[i],src[i+1])):
            continue
        if ref3 is not None:
            pitch = np.linalg.norm(ref3[i+1].mean(0)-ref3[i].mean(0))/dr[i]
            if not .7*REST_M<=pitch<=1.3*REST_M:
                continue
        intervals[i] = True
    if z is None:
        # Require an independently visible adjacent interval; do not normalize by the last station.
        corroborated = np.zeros_like(intervals)
        for i,j in zip(range(len(intervals)-1),range(1,len(intervals))):
            if (intervals[i] and intervals[j] and steps[i]@steps[j]>0 and
                    max(scales[i],scales[j])<=2*min(scales[i],scales[j])):
                corroborated[[i,j]] = True
        intervals = corroborated
    return (src,paired,intervals,ref3),None


def aperture(pred,mask,z):
    gap = old.v1.blob(mask==1)
    if len(gap)<old.v1.APERTURE_MIN_PX:
        return None,'no_aperture'
    points,vis = old.peaks(pred)
    lips,apex = points[:2],points[2]
    if not vis[:3].all():
        return None,'invisible_lips_or_apex'
    if (any(not old.near_mask(mask==b,p,2) for b,p in zip((2,3),lips)) or
            any(np.linalg.norm(gap-p,axis=1).min()>old.v1.LIP_DISTANCE_PX for p in points[:3])):
        return None,'unsupported_lips_or_apex'
    local = gap[np.linalg.norm(gap-apex,axis=1)<=6]
    if next(bracket(mask,local),None) is None:
        return None,'no_opposing_banks'
    if z is not None:
        banks = [old.bank_depth(mask,z,p,b) for p,b in zip(lips,(2,3))]
        if None in banks:
            return None,'missing_bank_depth'
        depths = z[local[:,1],local[:,0]]
        ds = depths[np.isfinite(depths)&(depths>0)]
        if len(ds) and not (ds>max(banks)+.002).all():
            return None,'flush_or_foreground_veto'
    return apex,None


def measure(chart,reason,pred,z,k):
    mask = pred['mask'][0].argmax(0).cpu().numpy()
    apex,veto = aperture(pred,mask,z)
    out = dict(s_m=None,aperture_supported=apex is not None,aperture_reason=veto,chord_deficit_m={},reason=reason)
    if chart is None:
        return out
    src,paired,intervals,ref3 = chart
    dst = src+old.v1._flow_at(pred['forward'],src)
    finite = np.isfinite(dst).all(-1)&(dst>=0).all(-1)&(dst<old.data.SIZE-1).all(-1)
    dst = np.where(finite[...,None],dst,0.)
    fb = np.linalg.norm(dst+old.v1._flow_at(pred['backward'],dst)-src,axis=-1)
    keep = paired&(finite&(fb<=1.5)).all(1)&np.array([all(old.near_mask(mask==b,p,1)
           for b,p in zip((2,3),row)) for row in dst])
    cur3 = None if z is None else planes(mask,z,dst,k,keep)
    if cur3 is not None:
        for i in np.flatnonzero(keep):
            if np.isfinite([ref3[i],cur3[i]]).all():
                out['chord_deficit_m'][str(STATIONS_V3[i])] = float(np.linalg.norm(ref3[i,0]-ref3[i,1])-
                                                                   np.linalg.norm(cur3[i,0]-cur3[i,1]))
    if apex is None:
        return dict(out,reason=veto)
    choices = []
    centres = dst.mean(1)
    for i in np.flatnonzero(intervals):
        if not keep[i:i+2].all() or not old.observed_interval(mask,dst[i],dst[i+1]):
            continue
        a,b = centres[i:i+2]
        ab = b-a
        if ab@ab<1:
            continue
        f = float((apex-a)@ab/(ab@ab))
        distance = np.linalg.norm(apex-(a+f*ab))
        if not 0<=f<=1 or distance>old.v1.LIP_DISTANCE_PX:
            continue
        if cur3 is not None:
            c0,c1 = cur3[i:i+2].mean(1)
            if not np.isfinite([c0,c1]).all():
                continue
            # Perspective-correct interpolation on the observed 3D work segment.
            f = (f/c1[2])/((1-f)/c0[2]+f/c1[2])
        rows = STATIONS_V3[i]+f*(STATIONS_V3[i+1]-STATIONS_V3[i])
        choices.append((distance,rows*.001))
    if not choices:
        return dict(out,reason='outside_observed_work_segment')
    return dict(out,reason=None,s_m=float(min(choices)[1]))
