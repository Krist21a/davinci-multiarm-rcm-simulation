"""Scorer-only truth/translated CAD probe. No solver, FK prior or detector receives truth."""
from collections import Counter, defaultdict

import numpy as np

import audit_keypoints
from markerless_tool_pose_v3 import render
from s1c_support_v2 import REPLAY_SHA
from s1c_support_v3 import RUN
import stage1_errata_v1_2 as err
from stage1_errata_v1_2 import io, data
from tcp_occlusion_gate_v1_2 import surface

RULE = ('271 paired frames per view. Count clear/blocked separately. On all coarse_clear 1mm-sigma frames '
        'the truth surface must pass (no skipping low support). Perturbed truth must be rejected for '
        'median bias or spread on >80% of all coarse_clear frames, not counting missing support as '
        'proof of bias rejection. Report all-frame and truth-pass-conditioned sensitivity too. '
        'A diagnostic with an oracle optical mask is not a detector preflight.')


def probe(a,prefix,k,z,cad,mask):
    Y = a['label_yaw_M']
    A = a[prefix+'cam_R'].T@Y[:3,:3]
    b = (Y[:3,3]-a[prefix+'cam_t'])@a[prefix+'cam_R']
    jaw = float(a['label_jaw_rad'])
    intr = a[prefix+'intrinsics']
    rendered = render(cad,A,b,jaw,k)
    if mask is None:
        crop,_ = data.native_crop(intr)
        raw = a[prefix+'depth'][crop]
        mask = (raw>0)&np.isfinite(rendered)&(np.abs(raw-rendered)<=.0005)
    identity = surface(z,mask,rendered,intr[3])
    moved = surface(z,mask,render(cad,A,b+[0.,0.,.0008],jaw,k),intr[3])
    return dict(identity=identity,plus_0p8mm=moved)


def summarize(rows):
    out = {}
    for key,rs in (('all',rows),('coarse_clear',[r for r in rows if r['visibility']=='coarse_clear']),
                   ('depth_blocked',[r for r in rows if r['visibility']=='depth_blocked']),
                   ('all_sigma1mm',[r for r in rows if np.isclose(r['sigma_m'],.001)]),
                   ('clear_sigma1mm',[r for r in rows if r['visibility']=='coarse_clear' and np.isclose(r['sigma_m'],.001)])):
        ok = [r for r in rs if r['identity']['passed']]
        def hits(samples):
            return sum(r['plus_0p8mm']['reason'] in ('surface_median_bias','surface_spread') for r in samples)
        out[key] = dict(n=len(rs),truth_pass=len(ok),truth_reasons=Counter(r['identity']['reason'] for r in rs),
                        displaced_reasons=Counter(r['plus_0p8mm']['reason'] for r in rs),displaced_bias_reject=hits(rs),
                        displaced_bias_reject_on_truth_pass=hits(ok))
    q,h = out['clear_sigma1mm'],out['coarse_clear']
    out['surface_preconditions'] = bool(q['n'] and q['truth_pass']==q['n'] and h['n'] and
                                        h['displaced_bias_reject']>.8*h['n'])
    return out


def replay():
    reg = io.read(data.checked(io.ROOT/'s1c_replay_v1/replay.json',REPLAY_SHA))
    eps = data.split_manifest('D_train')
    selected = []
    for key,h in reg['verified'].items():
        ep = eps[int(key)]
        verified = io.read(data.checked(io.ROOT/f's1c_replay_v1/ep{int(key):05d}_verified.json',h))
        if [f['frame_sha256'] for f in verified['frames']]!=[f['sha256'] for f in ep['frames']]:
            raise ValueError('not an identity-verified replay frame')
        selected.append(ep)
    if len(selected)!=16 or sum(len(e['frames']) for e in selected)!=271:
        raise ValueError('wrong replay cohort')
    return selected


def scorer_visibility(a,prefix):
    tcp = (a['label_tcp_M'][:3,3]-a[prefix+'cam_t'])@a[prefix+'cam_R']
    _,status = audit_keypoints.point_status(tcp,a[prefix+'depth'],a[prefix+'intrinsics'])
    return tcp,status


def main():
    err.bind('D_train')
    reg = RUN/'oracle_diagnostic_registration.json'
    io.write(reg,dict(amendment_sha256=err.SIGNED,rule=RULE,purpose='offline scorer only, optical oracle mask',
             source_sha256=io.sources('s1c_oracle_probe_v3.py','markerless_tool_pose_v3.py','../vision/tcp_occlusion_gate_v1_2.py')))
    eps = replay()
    cad = io.cutter(eps[0]['folder'].parents[2])
    rows = defaultdict(list)
    for ep in eps:
        for r in ep['frames']:
            with np.load(data.checked(ep['folder']/r['name'],r['sha256']),allow_pickle=False) as a:
                for view,pfx in zip(data.VIEWS,('','hd_')):
                    _,z,k = io.decoded(a,r,view)
                    _,vis = scorer_visibility(a,pfx)
                    rows[view].append(dict(index=ep['index'],frame=r['name'],sigma_m=r['sigma_m'],visibility=vis,
                                           **probe(a,pfx,k,z,cad,None)))
    summary = {v:summarize(rs) for v,rs in rows.items()}
    io.write(RUN/'oracle_diagnostic.json',dict(registration_sha256=data.sha(reg),summary=summary,
             allowed_to_release=False,frames=rows))
    print('oracle (not a release)',{v:[d['clear_sigma1mm'],d['coarse_clear']] for v,d in summary.items()},flush=True)


if __name__=='__main__':
    main()
