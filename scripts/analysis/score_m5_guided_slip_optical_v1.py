"""Seal narrow predictions before grading the matched slip optical acquisition."""
import argparse
import math
from pathlib import Path

import numpy as np

from audit_m5_guided_slip_terminal_trace_v1 import verify
from replay_cell_v2 import ROOT, digest, load, material_state, write
from m5_guided_bank_corridor_v3 import measure

ID = 'm5_guided_slip_optical_capture_v1'
SOURCE = 'm5_guided_slip_terminal_trace_v1'
REF = ROOT/'validation/task'/SOURCE
SPEC = ROOT/f'config/task/{ID}.json'


def event(r,name):
    return [e for e in r['events'] if e['event']==name]


def seal(out):
    report,registration = out/'slip_regrasp.json',out/'registration.json'
    r,lock,plan = load(report),load(registration),load(SPEC)
    if (lock['policy']!=ID or r['registration_sha256']!=digest(registration)
            or any(digest(ROOT/k)!=v for group in (lock['sources'],plan['pins']) for k,v in group.items())):
        raise ValueError('unregistered optical capture')
    return r,plan,dict(run_sha256=digest(report),registration_sha256=digest(registration),
                       scorer_sha256=digest(Path(__file__)))


def predict(out,frames):
    r,plan,identity = seal(out)
    optics = []
    camera = None
    for e in event(r,'slip_optical_pair'):
        if e['phase']!=plan['phases'][len(optics)]:
            raise ValueError('unregistered optical schedule')
        files = [verify(frames/ID,e[k],e[k+'_sha256']) for k in ('wide','narrow')]
        with np.load(files[0],allow_pickle=False) as w,np.load(files[1],allow_pickle=False) as n:
            pose = (w['cam_R'],w['cam_t'])
            if camera is None:
                camera = pose
            if (w['rgb'].shape!=(960,1280,3) or w['depth'].shape!=(960,1280)
                    or n['rgb'].shape!=(1920,2560,3) or n['measured'].shape!=(1920,2560)
                    or not np.array_equal(n['measured'],n['depth'])
                    or abs(float(w['hfov_rad'])-math.radians(70))>1e-6
                    or abs(float(n['hfov_rad'])-math.radians(20))>1e-6
                    or not all(np.array_equal(a,b) for a,b in zip(pose,camera,strict=True))
                    or not all(np.array_equal(x,n[k]) for x,k in zip(pose,('cam_R','cam_t'),strict=True))):
                raise ValueError('optical pair does not have the registered intrinsics and held pose')
            obs = measure(n['rgb'],n['measured'],far=n['far'].item(),sigma=0.)
        optics.append(dict(phase=e['phase'],tick=e['tick'],narrow_sha256=e['narrow_sha256'],
                           verdict=obs['verdict'],prefix_mm=obs['prefix_mm'],reason=obs['reason']))
    write(out/'predictions.json',dict(identity=identity,optics=optics))


def structure(f):
    with np.load(f,allow_pickle=False) as a:
        edges = a['edges']
    st = material_state(edges)
    return {k:st[k] for k in ('prefix_rows','farthest_row_end')},edges


def score(out,frames):
    r,plan,identity = seal(out)
    pp = out/'predictions.json'
    predictions = load(pp)
    if predictions['identity']!=identity:
        raise ValueError('prediction identity changed')
    old = load(REF/'slip_regrasp.json')
    tick = old['observations'][-1]['tick']
    prior_events = old['events']
    prefix = [o for o in r['observations'] if o['tick']<=tick]
    identical = (prefix==old['observations'] and r['events'][:len(prior_events)]==prior_events
                 and all(r[k]==old[k] for k in ('scenario','config','controller_sha256','strict_truth'))
                 and [t for t in r['log'] if t['world_tick']<tick]==old['log'][:-1])
    for e in prior_events:
        if e['event']=='terminal_trace_estimate':
            for x in (SOURCE,ID):
                verify(frames/x,e['file'],e['sha256'])
        if e['event'] in ('guided_prefix_review','retained_coded_exposure'):
            for x in (SOURCE,ID):
                verify(frames/x,e['file'],e['frame_sha256'])
    pairs,checkpoint = event(r,'slip_optical_pair'),event(r,'slip_optical_checkpoint')
    after = r['events'][len(prior_events):]
    rev = [e for e in after if e['event']=='guided_v2_segment']
    orig_st,orig_edges = structure(verify(REF,old['structure_file'],old['structure_sha256']))
    final = None
    still_equal = False
    if r.get('structure_file'):
        final,edges = structure(verify(out,r['structure_file'],r['structure_sha256']))
        still_equal = np.array_equal(orig_edges,edges)
    states = []
    for e in pairs:
        s,edges = structure(verify(out,e['structure'],e['structure_sha256']))
        still_equal = still_equal and np.array_equal(orig_edges,edges)
        states.append(dict(phase=e['phase'],**s))
        cert = [c for c in after if c['event']=='guided_prefix_review' and c['tick']==e['tick']]
        if len(cert)!=1 or not cert[0]['physically_closed'] or cert[0]['noise_sigma_m']!=0.:
            raise ValueError('pair did not record the native closed measured certificate')
        if (cert[0]['file'],cert[0]['frame_sha256'])!=(e['narrow'],e['narrow_sha256']):
            raise ValueError('pair is not the recorded same-tick certificate')
    if pairs and pairs[0]['phase']=='closed':
        trace_event = prior_events[-2]
        if trace_event['event']!='terminal_trace_estimate' or trace_event['tick']!=pairs[0]['tick']:
            raise ValueError('held pair is not the terminal trace pose')
        f = verify(frames/ID,pairs[0]['wide'],pairs[0]['wide_sha256'])
        t = verify(frames/SOURCE,trace_event['file'],trace_event['sha256'])
        with np.load(f,allow_pickle=False) as w,np.load(t,allow_pickle=False) as prior:
            identical = identical and all(np.array_equal(w[k],prior[k]) for k in ('rgb','depth'))
    optical = predictions['optics']
    wrong = [v for v in optical if v['verdict']=='TARGET']
    checks = dict(
        pre_branch_exact=identical,
        complete_paired_exposures=[e['phase'] for e in pairs]==plan['phases'],
        guarded_closed_reverse=bool(len(checkpoint)==1 and 0<checkpoint[0]['first_reverse_m']<=plan['max_first_backoff_m']
            and len(rev)==checkpoint[0]['waypoints']-1 and all(e['phase']=='slip_optical_reverse' and e['accepted'] for e in rev)),
        original_camera_budget=r.get('attempts_camera')==old['attempts_camera']
            and not any(e['event'] in ('guided_v2_camera','closed_active_look') for e in after),
        no_terminal_actuation_beyond_reverse=len(event(r,'closure'))==plan['closures']
            and not any(e['event'] in ('entry_bin_advance','guided_v2_optical','guided_v2_withdrawal','guided_v2_resume') for e in after)
            and r.get('actual_closed') is True and r.get('actual_ready') is False and r.get('final_state')=='FAILED',
        clean_and_unchanged_structure=bool(not r['error'] and not r['cleanup_error'] and r.get('strict_truth')
            and not event(r,'perception_error') and all(not x['faults'] and not x['torn'] for x in r['observations'])
            and still_equal and final==orig_st=={'prefix_rows':8,'farthest_row_end':9}),
        entrance_reads_below_8=any(e['phase']=='entrance' and (e['verdict'],e['prefix_mm'])==('BELOW',8) for e in optical),
        neither_frame_mislabels_target=not wrong,
    )
    decision = dict(identity=identity,predictions_sha256=digest(pp),passed=all(checks.values()),checks=checks,
                    reason=r['error'] or r.get('reason'),pairs=pairs,reverse_segments=rev,predictions=optical,
                    states=states,final_structure=final,final_state=r.get('final_state'),authorizes_motion=False,
                    changes_prior_acceptance=False)
    write(out/'decision.json',decision)
    print(decision,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=Path,required=True)
    a = p.parse_args()
    (predict if a.stage=='predict' else score)(a.out,a.frames)


if __name__=='__main__':
    main()
