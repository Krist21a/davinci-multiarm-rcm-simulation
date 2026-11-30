"""Calibrate only frozen S1-B predictions on D_cal; no gradient or held-out access."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy import ndimage
import torch

import markerless_stage1_data as data
from slit_lip_track_net import SlitLipTrackNet, sample_flow
from train_slit_lip_tracker import DOMAINS, RUN, write

ALPHA = .05
FB_LIMIT_PX = 1.5
APERTURE_MIN_PX = 2
LIP_DISTANCE_PX = 3.
N_ROWS = 14
PITCH_M = .001


def conformal(scores):
    values = sorted(float(s) for s in scores if s is not None)
    if any(v<0 or not math.isfinite(v) for v in values):
        raise ValueError('invalid nonconformity score')
    n = len(values)
    # Integer arithmetic gives the exact one-based ceil((n+1)*.95).
    k = (95*(n+1)+99)//100
    return dict(n=n,k=k,alpha=ALPHA,radius_m=values[k-1] if k<n else None,
                status='calibrated' if k<n else 'ABSTAIN')


def interval_m(estimate_m,radius_m):
    if estimate_m is None or radius_m is None:
        return None
    if not math.isfinite(estimate_m) or not math.isfinite(radius_m) or radius_m<0:
        raise ValueError('invalid conformal interval inputs')
    return [estimate_m-radius_m,estimate_m+radius_m]


def blob(mask):
    components,n = ndimage.label(mask)
    if n==0:
        return np.empty((0,2),dtype=int)
    counts = np.bincount(components.ravel())
    counts[0] = 0
    return np.column_stack(np.where(components==counts.argmax()))[:,::-1]


def seed_lattice(mask):
    banks = [blob(mask==j) for j in (2,3)]
    if any(len(p)<N_ROWS for p in banks):
        return None
    across = np.median(banks[1],axis=0)-np.median(banks[0],axis=0)
    if not np.linalg.norm(across)>0:
        return None
    along = np.array([-across[1],across[0]])/np.linalg.norm(across)
    if along[1]<0:
        along = -along
    out = np.zeros((N_ROWS,2,2),dtype=np.float32)
    for i,b in enumerate(banks):
        row = b@along
        r0,r1 = np.percentile(row,[2,98])
        if r1-r0<4:
            return None
        for j,at in enumerate(np.linspace(r0,r1,N_ROWS)):
            xys = b[np.abs(row-at)<=max(1.,(r1-r0)/(N_ROWS-1))]
            if not len(xys):
                return None
            centre = np.median(xys,axis=0)
            out[j,i] = xys[np.argmin(np.linalg.norm(xys-centre,axis=1))]
    return out


def _flow_at(flow,xy):
    arg = torch.as_tensor(xy.reshape(1,-1,2),device=flow.device,dtype=torch.float32)
    return sample_flow(flow,arg,(data.SIZE,data.SIZE))[0].cpu().numpy().reshape(xy.shape)


def _depth_points(depth,k,uv,valid):
    x,y = np.clip(uv.round().astype(int),0,data.SIZE-1).reshape(-1,2).T
    z = depth[y,x].reshape(uv.shape[:-1])
    ok = valid&(z>0)
    xyz = np.concatenate(((k[2:]-uv)*z[...,None]/k[:2],z[...,None]),axis=-1)
    return xyz,ok


def measure(ref_mask, pred, ref_depth, depth, k):
    """Secant material coordinate; ambiguity never yields a stop permit here."""
    out = dict(s_m=None,chord_deficit_m=None,reason='unresolved_banks')
    src = seed_lattice(ref_mask)
    if src is None:
        return out
    dst = src+_flow_at(pred['forward'],src)
    valid = np.isfinite(dst).all(-1)&(dst>=0).all(-1)&(dst<data.SIZE-1).all(-1)
    dst = np.where(valid[...,None],dst,0.)
    cycle = np.linalg.norm(dst+_flow_at(pred['backward'],dst)-src,axis=-1)
    valid &= np.isfinite(cycle)&(cycle<=FB_LIMIT_PX)
    mask = pred['mask'][0].argmax(0).cpu().numpy()
    ix = dst.round().astype(int)
    valid &= mask[ix[...,1],ix[...,0]]==np.array([2,3])
    paired = valid.all(1)
    if depth is not None:
        pa,ok_a = _depth_points(ref_depth,k,src,valid)
        pb,ok_b = _depth_points(depth,k,dst,valid)
        span = (ok_a&ok_b).all(1)
        if span.any():
            ref_span = np.linalg.norm(pa[:,0]-pa[:,1],axis=-1)
            cur_span = np.linalg.norm(pb[:,0]-pb[:,1],axis=-1)
            out.update(chord_deficit_m=float(np.median((ref_span-cur_span)[span])),
                       chords_m={str(j):float(cur_span[j]) for j in np.flatnonzero(span)})
    if paired.sum()<2:
        out['reason'] = 'no_cycle_consistent_bilateral_chart'
        return out
    gap = blob(mask==1)
    if len(gap)<APERTURE_MIN_PX:
        out['reason'] = 'no_visible_aperture'
        return out
    hp = pred['heat'][0].flatten(1).argmax(1).cpu().numpy()
    xy = np.column_stack((hp%data.SIZE,hp//data.SIZE))
    if (min(np.linalg.norm(gap-xy[2],axis=-1))>LIP_DISTANCE_PX or
            any(min(np.linalg.norm(gap-p,axis=-1))>LIP_DISTANCE_PX for p in xy[:2])):
        out['reason'] = 'aperture_not_corroborated_by_both_lips'
        return out
    if depth is not None:
        left,right = depth[xy[:2,1],xy[:2,0]]
        samples = depth[gap[:,1],gap[:,0]]
        if min(left,right)<=0 or not (samples>max(left,right)+.002).any():
            out['reason'] = 'no_measured_depth_gap'
            return out
    # Interpolate only in a surviving adjacent chart cell; no extrapolation.
    chart = dst.mean(axis=1)
    choices = []
    for j in range(N_ROWS-1):
        if not (paired[j] and paired[j+1]):
            continue
        axis = chart[j+1]-chart[j]
        den = float(axis@axis)
        if den<=0:
            continue
        t = float((xy[2]-chart[j])@axis)/den
        if 0<=t<=1:
            choices.append((np.linalg.norm(xy[2]-chart[j]-t*axis),(j+t)*PITCH_M))
    if not choices:
        out['reason'] = 'apex_outside_visible_chart'
        return out
    distance,estimate = min(choices)
    if distance>LIP_DISTANCE_PX:
        out['reason'] = 'apex_off_chart'
        return out
    out.update(s_m=estimate,reason=None)
    return out


def bind_model():
    reg,fit = RUN/'registration.json', RUN/'fit.json'
    reg_hash = data.sha(reg)
    spec = json.loads(reg.read_bytes())
    summary = json.loads(fit.read_bytes())
    if (not summary['complete'] or spec['development_audit_sha256']!=data.AUDIT_SHA256
            or spec['selected_episodes']!=list(range(320))):
        raise ValueError('full D_train fit required')
    for name,digest in spec['source_sha256'].items():
        data.checked(Path(__file__).resolve().parent/name,digest)
    receipt = summary['epochs'][-1]
    ckpt = torch.load(data.checked(receipt['checkpoint'],receipt['sha256']),map_location='cpu',weights_only=True)
    if ckpt['registration_sha256']!=reg_hash or ckpt['epoch']!=spec['epochs']:
        raise ValueError('checkpoint tied to a different fit')
    model = SlitLipTrackNet().cuda().eval()
    model.load_state_dict(ckpt['model'])
    return model,receipt['sha256']


@torch.inference_mode()
def predict_episode(model, ep, view, stream):
    prefix = 'hd_' if view=='hd' else ''
    ref = []
    result = []
    for r in ep['frames'][ep['reference']:]:
        with np.load(data.checked(ep['folder']/r['name'],r['sha256']),allow_pickle=False) as a:
            rgb,depth,k,_ = data.sensor_crop(a,r,view,stream)
            y = torch.from_numpy(data.image_channels(rgb,depth))[None].cuda()
            K = torch.from_numpy(k)[None].cuda()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                if not ref:
                    m = model(y,y,K)['mask'][0].argmax(0).cpu().numpy()
                    ref = y,m,depth
                pred = model(ref[0],y,K)
            row = measure(ref[1],pred,ref[2],depth,k)
            row.update(frame=r['name'],structural_m=float(a['label_cut_length']))
            result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',default='D_cal')
    args = parser.parse_args()
    if args.split!='D_cal':
        parser.error('this calibration only supports D_cal; H1 remains locked')
    episodes = data.split_manifest('D_cal')
    model,model_sha = bind_model()
    out = RUN.parent/'s1b_calibration_v1'
    out.mkdir(exist_ok=False)
    reg = out/'registration.json'
    write(reg,dict(split='D_cal',development_audit_sha256=data.AUDIT_SHA256,model_sha256=model_sha,
                   source_sha256=data.sha(__file__),alpha=ALPHA,domains=DOMAINS,fb_limit_px=FB_LIMIT_PX,
                   aperture_min_px=APERTURE_MIN_PX,lip_distance_px=LIP_DISTANCE_PX,
                   nonconformity='Maximum absolute material-length error over each episode with a finite estimate. '
                                 'Do not substitute residuals for abstentions; use 1-based k<n or abstain.',
                   scope='Development calibration only, never a control or release permit'))
    started = time.monotonic()
    summary = {}
    for view,stream in DOMAINS:
        rows = []
        for ep in episodes:
            frames = predict_episode(model,ep,view,stream)
            residuals = [abs(f['structural_m']-f['s_m']) for f in frames if f['s_m'] is not None]
            rows.append(dict(index=ep['index'],state=ep['state'],guide_band_m=ep['guide_band_m'],
                             residual_m=max(residuals,default=None),frames=frames))
        domain = f'{view}_{stream}'
        summary[domain] = conformal(r['residual_m'] for r in rows)
        for r in rows:
            for frame in r['frames']:
                frame['interval_m'] = interval_m(frame['s_m'],summary[domain]['radius_m'])
        write(out/f'{domain}.json',dict(calibration=summary[domain],episodes=rows))
        print(f'{domain}: {summary[domain]}',flush=True)
    write(out/'calibration.json',dict(registration_sha256=data.sha(reg),domains=summary,
                                     wall_s=time.monotonic()-started,holdout_release=False))


if __name__=='__main__':
    main()
