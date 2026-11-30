"""Two separate, write-once stages: intact D_train falsification then episode-level D_cal."""
import argparse
from collections import Counter

import numpy as np
import torch

from calibrate_conformal_stage1 import interval_m
from calibrate_conformal_stage1_v3 import error_stats
from markerless_stage1_supervision import ANCHORS
import s1b_reader_v3_1 as reader
from slit_lip_track_net_v3 import TrackerV3
import stage1_errata_v1_2 as err
from stage1_errata_v1_2 import data, io


@torch.inference_mode()
def run(split,version):
    err.bind(split)
    v4 = version=='v4'
    train = io.ROOT/('s1b_dev_v4' if v4 else 's1b_dev_v3')
    dest = io.ROOT/('s1b_calibration_'+version)
    fit = io.read(train/'fit.json')
    trainreg = io.read(data.checked(train/'registration.json',fit['registration_sha256']))
    (err.check if v4 else io.verify_sources)(trainreg)
    rows = tuple(trainreg['station_ids'])
    if rows!=((0,3,6,9,12) if v4 else (0,3,6,9,10)) or not fit['complete'] or len(fit['epochs'])!=6:
        raise ValueError('wrong stations or incomplete fit')
    last = fit['epochs'][-1]
    if not v4 and last['sha256']!=err.WEIGHTS_V3:
        raise ValueError('v3 must be frozen')
    ck = torch.load(data.checked(last['checkpoint'],last['sha256']),map_location='cpu',weights_only=True)
    if ck['epoch']!=6 or ck['registration_sha256']!=fit['registration_sha256']:
        raise ValueError('unbound weights')
    model = TrackerV3().cuda().eval().requires_grad_(False)
    model.load_state_dict(ck['model'])
    pre = split=='D_train'
    spec = dict(version=version,amendment_sha256=err.SIGNED,fit_sha256=data.sha(train/'fit.json'),
                checkpoint_sha256=last['sha256'],rows=list(rows),fb_px=1.5,alpha=.05,k_rule='1<=k<=n',
                cohort='Same 16 training trajectories, all 152 uncut sheet frames; 40 D_cal, loaded-to-end only.',
                trigger_v4='Matched stream: Main calibrated with n>=30 AND HD n<25 with lip visibility / '
                'heatmap corroboration the largest combined rejection family. No parameter selection on D_cal.',
                source_sha256=io.sources('stage1_errata_v1_2.py','s1b_reader_v3_1.py','calibrate_conformal_stage1_v3_1.py'))
    reg = dest/'registration.json'
    if pre:
        dest.mkdir(exist_ok=False)
        io.write(reg,spec)
    else:
        if io.read(reg)!=spec:
            raise ValueError('frozen reader changed after preflight')
        proof = io.read(dest/'uncut_preflight.json')
        if (proof['registration_sha256']!=data.sha(reg) or not proof['passed'] or len(proof['domains'])!=4 or
                any(r['frames']!=152 or r['aperture_fp'] or r['length_fp'] for r in proof['domains'].values())):
            raise ValueError('preflight blocked D_cal')
        io.write(dest/'calibration_registration.json',dict(registration_sha256=data.sha(reg),split='D_cal',
                 preflight_sha256=data.sha(dest/'uncut_preflight.json')))
    eps = data.split_manifest(split)
    if pre:
        eps = [eps[i] for i in io.read(io.ROOT/'s1_diag_v2/registration.json')['indices']]
    domains = {}
    for view in data.VIEWS:
        records = {s:[] for s in data.STREAMS}
        for ep in eps:
            refs,charts,series = {},{},{s:[] for s in data.STREAMS}
            reftruth = prev = None
            for i,r in enumerate(ep['frames']):
                if not r['has_sheet'] or (not pre and i<ep['reference']):
                    continue
                with np.load(data.checked(ep['folder']/r['name'],r['sha256']),allow_pickle=False) as a:
                    structural = float(a['label_cut_length'])
                    if pre and structural!=0:
                        continue
                    rgb,z,k = io.decoded(a,r,view)
                    K = torch.from_numpy(k)[None].cuda()
                    start = i<=ep['reference']
                    for s in data.STREAMS:
                        d = z if s=='stream_rgbd' else None
                        x = torch.from_numpy(data.image_channels(rgb,d))[None].cuda()
                        if start:
                            refs[s] = x
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            pred = model(refs[s],x,K)
                        if start:
                            charts[s] = reader.seed_chart(pred,pred['mask'][0].argmax(0).cpu().numpy(),d,k,rows,v4)
                        res = reader.measure(*charts[s],pred,d,k,rows,v4)
                        series[s].append(dict(res,frame=r['name'],structural_m=structural))
                    if pre:
                        continue
                    nodes = a['label_nodes'].reshape(-1,3)[ANCHORS].reshape(14,2,3)[list(rows)]
                    truth = np.linalg.norm(nodes[:,0]-nodes[:,1],axis=1)
                    if start:
                        reftruth = truth
                    closed = abs(float(a['label_jaw_rad']))<=1e-7
                    pose = a['label_tcp_M']
                    eligible = not start and closed and ep['guide_band_m'] is not None and ep['guide_band_m']<=.0005
                    hold = eligible and prev is not None and prev[0] and np.allclose(pose,prev[1],rtol=0,atol=1e-7)
                    prev = closed,pose
                    stereo = series['stream_rgbd'][-1]
                    stereo.update(closed_eligible=eligible,stationary_hold=bool(hold),chord_errors_m={
                        j:abs(val-(reftruth[rows.index(int(j))]-truth[rows.index(int(j))])) for j,val in
                        stereo['chord_deficit_m'].items()} if eligible else {})
            for s,fs in series.items():
                residuals = [abs(f['s_m']-f['structural_m']) for f in fs if f['s_m'] is not None]
                records[s].append(dict(index=ep['index'],residual_m=max(residuals,default=None),frames=fs))
        for s,rs in records.items():
            fs = [f for ep in rs for f in ep['frames']]
            key = view+'_'+s
            reasons = Counter(f['reason'] or 'estimated' for f in fs)
            if pre:
                domains[key] = dict(frames=len(fs),aperture_fp=sum(f['aperture_supported'] for f in fs),
                                    length_fp=sum(f['s_m'] is not None for f in fs),reasons=reasons)
                continue
            scores = sorted(e['residual_m'] for e in rs if e['residual_m'] is not None)
            d = dict(err.conformal(scores),residuals_m=scores,residual_summary_m=error_stats(scores),
                     episodes=len(rs),frames=len(fs),reasons=reasons,extended_frames=sum(f.get('extended',False) for f in fs),
                     bridged_frames=sum(f.get('bridged',False) for f in fs))
            if s=='stream_rgbd':
                for subset in ('stationary_hold','closed_eligible'):
                    group = [f for f in fs if f[subset]]
                    vals = [v for f in group for v in f['chord_errors_m'].values()]
                    d[subset] = dict(eligible_frames=len(group),observed_frames=sum(bool(f['chord_errors_m']) for f in group),
                                     possible_stations=len(group)*len(rows),absolute_error_m=error_stats(vals))
            for f in fs:
                f['interval_m'] = interval_m(f['s_m'],d['radius_m'])
            domains[key] = d
            io.write(dest/(key+'.json'),dict(summary=d,episodes=rs))
    if pre:
        passed = len(domains)==4 and all(d['frames']==152 and d['aperture_fp']==d['length_fp']==0 for d in domains.values())
        io.write(dest/'uncut_preflight.json',dict(registration_sha256=data.sha(reg),passed=passed,domains=domains))
        if not passed:
            raise RuntimeError('uncut false positive or cohort mismatch; D_cal prohibited')
    else:
        trigger = {}
        for s in data.STREAMS:
            m,h = (domains[v+'_'+s] for v in data.VIEWS)
            counts = Counter(h['reasons'])
            optical = sum(counts.pop(k,0) for k in ('invisible_lips_or_apex','heatmap_gap_mismatch','heatmap_lip_bank_mismatch'))
            counts.pop('estimated',None)
            trigger[s] = m['status']=='calibrated' and m['n']>=30 and h['n']<25 and optical>max(counts.values(),default=0)
        io.write(dest/'calibration.json',dict(domains=domains,registration_sha256=data.sha(reg),
                 v4_trigger_by_stream=trigger if not v4 else None,release=False))
    print(version,split,{k:{a:d[a] for a in (('frames','aperture_fp','length_fp') if pre else ('n','k','radius_m'))}
                         for k,d in domains.items()},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split',choices=('D_train','D_cal'),required=True)
    parser.add_argument('--version',choices=('v3_1','v4'),default='v3_1')
    args = parser.parse_args()
    run(args.split,args.version)
