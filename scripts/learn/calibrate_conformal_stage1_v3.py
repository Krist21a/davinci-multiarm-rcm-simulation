"""D_train uncut falsification first; a separate frozen forward-only D_cal calibration second."""
import argparse
from collections import Counter

import numpy as np
import torch

import calibrate_conformal_stage1 as baseline
from markerless_stage1_supervision import ANCHORS
from s1b_reader_v3 import STATIONS_V3, measure, seed_chart_v3
from slit_lip_track_net_v3 import TrackerV3
import stage1_amendment_io as io
from stage1_amendment_io import data

RUN = io.ROOT/'s1b_dev_v3'
CAL = io.ROOT/'s1b_calibration_v3'


def error_stats(xs):
    return dict(n=len(xs),min=float(min(xs)) if xs else None,p50=float(np.median(xs)) if xs else None,
                mean=float(np.mean(xs)) if xs else None,max=float(max(xs)) if xs else None)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split',choices=('D_train','D_cal'),required=True)
    split = p.parse_args().split
    io.bind(split)
    fit = io.read(RUN/'fit.json')
    io.verify_sources(io.read(data.checked(RUN/'registration.json',fit['registration_sha256'])))
    if not fit['complete'] or [e['epoch'] for e in fit['epochs']]!=list(range(1,7)):
        raise ValueError('full six epochs required')
    last = fit['epochs'][-1]
    ck = torch.load(data.checked(last['checkpoint'],last['sha256']),weights_only=True,map_location='cpu')
    if ck['epoch']!=6 or ck['registration_sha256']!=fit['registration_sha256']:
        raise ValueError('checkpoint mismatch')
    model = TrackerV3().cuda().eval().requires_grad_(False)
    model.load_state_dict(ck['model'])
    pre = split=='D_train'
    negative = RUN/'uncut_preflight.json'
    if not pre:
        proof = io.read(negative)
        if (not proof['passed'] or proof['checkpoint_sha256']!=last['sha256'] or len(proof['domains'])!=4 or
                any(r['frames']!=152 or r['aperture_false_positive'] or r['length_false_positive']
                    for r in proof['domains'].values())):
            raise ValueError('uncut preflight not qualified')
        CAL.mkdir(exist_ok=False)
        io.write(CAL/'registration.json',dict(amendment_sha256=io.SIGNED,checkpoint_sha256=last['sha256'],
              preflight_sha256=data.sha(negative),split=split,alpha=.05,one_based_k_strictly_less_than_n=True,
              source_sha256=io.sources('calibrate_conformal_stage1_v3.py','s1b_reader_v3.py')))
    eps = data.split_manifest(split)
    if pre:
        ids = io.read(io.ROOT/'s1_diag_v2/registration.json')['indices']
        eps = [eps[i] for i in ids]
    domains = {}
    for v in data.VIEWS:
        per = {s:[] for s in data.STREAMS}
        for ep in eps:
            refs,charts,records = {},{}, {s:[] for s in data.STREAMS}
            ref_truth = prev = None
            for i,r in enumerate(ep['frames']):
                if not pre and i<ep['reference']:
                    continue
                with np.load(data.checked(ep['folder']/r['name'],r['sha256']),allow_pickle=False) as a:
                    if not r['has_sheet'] or (pre and float(a['label_cut_length'])!=0):
                        continue
                    rgb,z,k = io.decoded(a,r,v)
                    K = torch.from_numpy(k)[None].cuda()
                    is_ref = i==ep['reference']
                    structural = float(a['label_cut_length'])
                    nodes = a['label_nodes'].reshape(-1,3)[ANCHORS].reshape(14,2,3)[list(STATIONS_V3)]
                    truth = np.linalg.norm(nodes[:,0]-nodes[:,1],axis=1)
                    if is_ref:
                        ref_truth = truth
                    closed = abs(float(a['label_jaw_rad']))<=1e-7
                    pose = a['label_tcp_M']
                    hold = closed and prev is not None and prev[0] and np.allclose(pose,prev[1],rtol=0,atol=1e-7)
                    prev = closed,pose
                    for s in data.STREAMS:
                        d = z if s=='stream_rgbd' else None
                        x = torch.from_numpy(data.image_channels(rgb,d))[None].cuda()
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            if i<=ep['reference']:
                                refs[s] = x
                            pred = model(refs[s],x,K)
                        if i<=ep['reference']:
                            charts[s] = seed_chart_v3(pred,pred['mask'][0].argmax(0).cpu().numpy(),d,k)
                        out = measure(*charts[s],pred,d,k)
                        eligible = (not pre and s=='stream_rgbd' and ep['guide_band_m'] is not None
                                    and ep['guide_band_m']<=.0005 and closed and not is_ref)
                        err = {j:abs(c-(ref_truth[STATIONS_V3.index(int(j))]-truth[STATIONS_V3.index(int(j))]))
                               for j,c in out['chord_deficit_m'].items()} if eligible else {}
                        records[s].append(dict(out,frame=r['name'],structural_m=structural,
                                               closed_eligible=eligible,stationary_hold=eligible and bool(hold),
                                               chord_errors_m=err))
            for s,frames in records.items():
                residual = [abs(r['s_m']-r['structural_m']) for r in frames if r['s_m'] is not None]
                per[s].append(dict(index=ep['index'],guide_band_m=ep['guide_band_m'],frames=frames,
                                   residual_m=max(residual,default=None)))
        for s,rows in per.items():
            key = v+'_'+s
            frames = [f for r in rows for f in r['frames']]
            if pre:
                domains[key] = dict(frames=len(frames),aperture_false_positive=sum(f['aperture_supported'] for f in frames),
                                    length_false_positive=sum(f['s_m'] is not None for f in frames),
                                    reasons=dict(Counter(f['aperture_reason'] or 'positive' for f in frames)))
            else:
                scores = sorted(r['residual_m'] for r in rows if r['residual_m'] is not None)
                summary = dict(baseline.conformal(scores),episodes=len(rows),residuals_m=scores,
                               residual_summary_m=error_stats(scores),reasons=dict(Counter(f['reason'] or 'estimated' for f in frames)))
                for subset in ('stationary_hold','closed_eligible'):
                    hs = [f for f in frames if f[subset]]
                    errors = [x for f in hs for x in f['chord_errors_m'].values()]
                    summary['chords_'+subset] = dict(eligible_frames=len(hs),observed_frames=sum(bool(f['chord_errors_m']) for f in hs),
                                                       possible_stations=5*len(hs),absolute_error_m=error_stats(errors))
                for f in frames:
                    f['interval_m'] = baseline.interval_m(f['s_m'],summary['radius_m'])
                domains[key] = summary
                io.write(CAL/(key+'.json'),dict(summary=summary,episodes=rows))
    if pre:
        passed = all(r['frames']==152 and r['aperture_false_positive']==r['length_false_positive']==0 for r in domains.values())
        io.write(negative,dict(checkpoint_sha256=last['sha256'],passed=passed,domains=domains))
        if not passed:
            raise ValueError('uncut fail: no S1-B D_cal access authorized')
    else:
        io.write(CAL/'calibration.json',dict(registration_sha256=data.sha(CAL/'registration.json'),domains=domains,
                                            holdout_release=False))
    print(domains,flush=True)


if __name__=='__main__':
    main()
