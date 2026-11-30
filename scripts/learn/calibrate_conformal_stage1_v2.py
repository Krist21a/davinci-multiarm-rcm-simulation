"""Fail-closed D_cal reader: sparse identified material stations, positive local depth evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

import markerless_stage1_data as data
import calibrate_conformal_stage1 as v1
from cache_s1b_v2 import DIAG, DIAG_SHA, write
from slit_lip_track_net_v2 import STATIONS
from s1b_station_context_v2 import StationTracker

RUN = data.ROOT.parent/'s1b_dev_v2'
OUT = data.ROOT.parent/'s1b_calibration_v2'
LOCAL_PX = 6


def peaks(pred):
    heat = pred['heat'][0].float()
    index = heat.flatten(1).argmax(1).cpu().numpy()
    xy = np.column_stack((index%heat.shape[2],index//heat.shape[2]))
    visible = ((pred['visibility'][0]>0)&(heat.flatten(1).amax(1)>0)).cpu().numpy()
    return xy,visible


def near_mask(mask,xy,radius):
    if not mask.any():
        return False
    x,y = xy.round().astype(int)
    lo,hi = np.maximum((x-radius,y-radius),0),np.minimum((x+radius+1,y+radius+1),mask.shape[::-1])
    yy,xx = np.where(mask[lo[1]:hi[1],lo[0]:hi[0]])
    return bool(np.any((xx+lo[0]-x)**2+(yy+lo[1]-y)**2<=radius**2))


def bank_depth(mask,z,point,bank):
    x,y = point.round().astype(int)
    rr = LOCAL_PX
    y0,x0 = max(0,y-rr),max(0,x-rr)
    sub = np.s_[y0:y+rr+1,x0:x+rr+1]
    ds = z[sub]
    yy,xx = np.ogrid[:ds.shape[0],:ds.shape[1]]
    ok = (mask[sub]==bank)&np.isfinite(ds)&(ds>0)&((xx+x0-x)**2+(yy+y0-y)**2<=rr**2)
    return float(np.median(ds[ok])) if ok.sum()>=3 else None


def observed_interval(mask,first,last):
    for bank,a,b in zip((2,3),first,last):
        samples = np.linspace(a,b,1+int(np.ceil(np.linalg.norm(b-a))))
        if not all(near_mask(mask==bank,p,1) for p in samples):
            return False
    return True


def gap_depth(mask,z,lips,gap,apex):
    banks = [bank_depth(mask,z,p,i) for i,p in zip((2,3),lips)]
    if None in banks:
        return 'no_local_valid_bank_depth'
    pts = gap[np.linalg.norm(gap-apex,axis=1)<=LOCAL_PX]
    depths = z[pts[:,1],pts[:,0]]
    depths = depths[np.isfinite(depths)&(depths>0)]
    if not len(depths):
        return 'gap_interior_all_invalid'
    if not np.median(depths)>max(banks)+.002:
        return 'no_measured_depth_gap'
    return None


def seed_chart(pred,mask,ref_z,k):
    xy,ok = peaks(pred)
    src,visible = xy[3:].reshape(-1,2,2),ok[3:].reshape(-1,2)
    visible &= mask[src[...,1],src[...,0]]==np.array([2,3])
    valid = visible.all(1)
    if not valid[0] or valid.sum()<3:
        return None,'no_visible_entry_and_scale'
    centres = src.mean(1)
    ids = np.where(valid)[0]
    seg = np.diff(centres[ids],axis=0)
    spans = np.linalg.norm(seg,axis=1)
    scales = spans/np.diff(np.array(STATIONS)[ids])
    if np.min(scales)<=0 or max(scales)>2*min(scales) or (seg@seg[0]<=0).any():
        return None,'inconsistent_station_scale'
    if ref_z is not None:
        # Check the independent measured reference geometry against the nominal sheet pitch.
        # Use only local bank samples, not raw depth, when the pixel centre is a stereo hole.
        coords = []
        for row in src[ids]:
            ds = [bank_depth(mask,ref_z,p,b) for p,b in zip(row,(2,3))]
            if None in ds:
                return None,'no_reference_scale_depth'
            ds = np.array(ds)
            coords.append(np.column_stack(((k[2:]-row)*ds[:,None]/k[:2],ds)).mean(0))
        pitch = np.linalg.norm(np.diff(coords,axis=0),axis=1)/np.diff(np.array(STATIONS)[ids])
        if np.any((pitch<.7*v1.PITCH_M)|(pitch>1.3*v1.PITCH_M)):
            return None,'uncorroborated_reference_metric_scale'
    else:
        # With no depth, use the separately identified stations as independent scale checks.
        # Test interior stations against their material fractions, rather than stretching visible tips.
        delta = centres[ids[-1]]-centres[0]
        interval = STATIONS[ids[-1]]
        fraction = (centres[ids]-centres[0])@delta/(delta@delta)
        if np.any(abs(fraction*interval-np.array(STATIONS)[ids])>1):
            return None,'uncorroborated_reference_row_scale'
    # The near material end must be next to the visible cutter, not selected by screen y.
    tool = np.column_stack(np.where(mask==4))[:,::-1]
    if not len(tool):
        return None,'entry_tool_unobserved'
    first,last = (np.linalg.norm(tool-centres[i],axis=1).min() for i in (0,ids[-1]))
    if first+2>=last or first>max(4.,np.linalg.norm(src[0,0]-src[0,1])):
        return None,'ambiguous_tool_entry'
    intervals = [valid[j] and valid[j+1] and observed_interval(mask,src[j],src[j+1])
                 for j in range(len(STATIONS)-1)]
    if not any(intervals):
        return None,'disconnected_reference_banks'
    return (src.astype(np.float32),valid,intervals),None


def reader(chart,chart_reason,pred,ref_z,z,k):
    out = dict(s_m=None,chord_deficit_m=None,reason=chart_reason)
    if chart is None:
        return out
    src,valid,intervals = chart
    mask = pred['mask'][0].argmax(0).cpu().numpy()
    dst = src+v1._flow_at(pred['forward'],src)
    inside = np.isfinite(dst).all(-1)&(dst>=0).all(-1)&(dst<data.SIZE-1).all(-1)
    dst = np.where(inside[...,None],dst,0.)
    cycle = np.linalg.norm(dst+v1._flow_at(pred['backward'],dst)-src,axis=-1)
    paired = (inside&(cycle<=v1.FB_LIMIT_PX)).all(1)&valid
    ix = dst.round().astype(int)
    paired &= (mask[ix[...,1],ix[...,0]]==np.array([2,3])).all(1)
    if z is not None:
        pa,oa = v1._depth_points(ref_z,k,src,np.tile(paired[:,None],(1,2)))
        pb,ob = v1._depth_points(z,k,dst,np.tile(paired[:,None],(1,2)))
        accept = (oa&ob).all(1)
        if accept.any():
            chords = np.linalg.norm(pb[:,1]-pb[:,0],axis=1)
            out['chords_m'] = {str(STATIONS[j]):float(chords[j]) for j in np.where(accept)[0]}
            out['chord_deficit_m'] = float(np.median((np.linalg.norm(pa[:,1]-pa[:,0],axis=1)-chords)[accept]))
    gap = v1.blob(mask==1)
    if len(gap)<v1.APERTURE_MIN_PX:
        return dict(out,reason='no_visible_aperture')
    xy,vis = peaks(pred)
    if not vis[:3].all():
        return dict(out,reason='invisible_lip_or_apex')
    lips,apex = xy[:2],xy[2]
    if (any(not near_mask(mask==b,p,2) for b,p in zip((2,3),lips))
            or any(np.linalg.norm(gap-p,axis=1).min()>v1.LIP_DISTANCE_PX for p in xy[:3])):
        return dict(out,reason='aperture_not_corroborated_by_both_lips')
    if z is not None:
        reason = gap_depth(mask,z,lips,gap,apex)
        if reason:
            return dict(out,reason=reason)
    centres = dst.mean(1)
    choices = []
    for i in range(len(STATIONS)-1):
        if not intervals[i] or not paired[i:i+2].all() or not observed_interval(mask,dst[i],dst[i+1]):
            continue
        axis = centres[i+1]-centres[i]
        den = axis@axis
        if den<1:
            continue
        u = (apex-centres[i])@axis/den
        if 0<=u<=1:
            choices.append((np.linalg.norm(apex-centres[i]-u*axis),
                            (STATIONS[i]+u*(STATIONS[i+1]-STATIONS[i]))*v1.PITCH_M))
    if not choices or min(choices)[0]>v1.LIP_DISTANCE_PX:
        return dict(out,reason='apex_outside_verified_station_interval')
    return dict(out,s_m=float(min(choices)[1]),reason=None)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',default='D_cal')
    if parser.parse_args().split!='D_cal':
        parser.error('only D_cal is authorized')
    data.checked(DIAG,DIAG_SHA)
    reg = json.loads((RUN/'registration.json').read_bytes())
    fit = json.loads((RUN/'fit.json').read_bytes())
    if (not fit['complete'] or fit['registration_sha256']!=data.sha(RUN/'registration.json')
            or reg['epochs_per_domain']<6 or reg['calibration_source_sha256']!=data.sha(__file__)):
        raise ValueError('incomplete or unbound fit/measurement')
    for source,digest in reg['source_sha256'].items():
        data.checked(Path(__file__).resolve().parent/source,digest)
    if (reg['indices']!=list(range(320)) or len(fit['epochs'])!=reg['epochs_per_domain'] or
            any(set(r['domains'])!={v+'_'+s for v,s in v1.DOMAINS} or
                any(d['pairs']!=reg['domain_pairs'] for d in r['domains'].values()) for r in fit['epochs'])):
        raise ValueError('incomplete domain coverage')
    last = fit['epochs'][-1]
    ck = torch.load(data.checked(last['checkpoint'],last['sha256']),weights_only=True,map_location='cpu')
    if ck['registration_sha256']!=fit['registration_sha256'] or ck['epoch']!=len(fit['epochs']):
        raise ValueError('unbound checkpoint')
    model = StationTracker().cuda().eval()
    model.load_state_dict(ck['model'])
    episodes = data.split_manifest('D_cal')
    OUT.mkdir(exist_ok=False)
    write(OUT/'registration.json',dict(split='D_cal',fit_sha256=data.sha(RUN/'fit.json'),
          checkpoint_sha256=last['sha256'],source_sha256=data.sha(__file__),reference_sha256=data.sha(v1.__file__),
          alpha=v1.ALPHA,cycle_px=v1.FB_LIMIT_PX,depth_gap_m=.002,local_bank_radius_px=LOCAL_PX,
          nonconformity='Maximum absolute error per episode with a finite estimate; unchanged one-based k<n.'))
    domains = {}
    for view,stream in v1.DOMAINS:
        rows,failures = [],Counter()
        for ep in episodes:
            records = []
            for i,r in enumerate(ep['frames'][ep['reference']:]):
                with np.load(data.checked(ep['folder']/r['name'],r['sha256']),allow_pickle=False) as a:
                    rgb,z,k,_ = data.sensor_crop(a,r,view,stream)
                    x = torch.from_numpy(data.image_channels(rgb,z))[None].cuda()
                    K = torch.from_numpy(k)[None].cuda()
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        if i==0:
                            ref,ref_z = x,z
                        pred = model(ref,x,K)
                    if i==0:
                        chart,reason = seed_chart(pred,pred['mask'][0].argmax(0).cpu().numpy(),ref_z,k)
                    f = reader(chart,reason,pred,ref_z,z,k)
                    f.update(frame=r['name'],structural_m=float(a['label_cut_length']))
                    records.append(f)
                    failures[f['reason'] or 'estimated'] += 1
            res = [abs(f['structural_m']-f['s_m']) for f in records if f['s_m'] is not None]
            rows.append(dict(index=ep['index'],guide_band_m=ep['guide_band_m'],residual_m=max(res,default=None),
                             frames=records))
        key = view+'_'+stream
        residuals = [r['residual_m'] for r in rows if r['residual_m'] is not None]
        domains[key] = dict(v1.conformal(residuals),residuals_m=sorted(residuals),reasons=dict(failures))
        for row in rows:
            for f in row['frames']:
                f['interval_m'] = v1.interval_m(f['s_m'],domains[key]['radius_m'])
        write(OUT/(key+'.json'),dict(summary=domains[key],episodes=rows))
        print(key,domains[key],flush=True)
    write(OUT/'calibration.json',dict(registration_sha256=data.sha(OUT/'registration.json'),domains=domains,
                                      holdout_release=False))


if __name__=='__main__':
    main()
