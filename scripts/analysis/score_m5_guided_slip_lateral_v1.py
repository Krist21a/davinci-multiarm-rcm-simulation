"""Grade the single guarded lateral exposure without merging it with the baseline."""
import argparse
import math
from pathlib import Path

import numpy as np

from audit_m5_guided_slip_row9_geometry_v1 import analyze, native
from replay_cell_v2 import ROOT, digest, load, write
from score_m5_guided_slip_optical_v1 import event, structure, verify

ID = 'm5_guided_slip_lateral_capture_v1'
PRIOR = 'm5_guided_slip_optical_capture_v1'
REF = ROOT/'validation/task'/PRIOR
SPEC = ROOT/f'config/task/{ID}.json'


def seal(out):
    report,registration = out/'slip_regrasp.json',out/'registration.json'
    r,lock,plan = load(report),load(registration),load(SPEC)
    if (lock['policy']!=ID or r['registration_sha256']!=digest(registration)
            or any(digest(ROOT/k)!=v for group in (lock['sources'],plan['pins']) for k,v in group.items())):
        raise ValueError('unregistered lateral capture')
    row_sources = load(ROOT/'validation/task/m5_guided_slip_row9_geometry_v1/registration.json')['sources']
    if any(digest(ROOT/k)!=v for k,v in row_sources.items()):
        raise ValueError('row-9 diagnostic source changed')
    return r,plan,dict(run_sha256=digest(report),registration_sha256=digest(registration),
                       scorer_sha256=digest(Path(__file__)))


def check_pair(folder,e):
    files = [verify(folder,e[k],e[k+'_sha256']) for k in ('wide','narrow')]
    with np.load(files[0],allow_pickle=False) as w,np.load(files[1],allow_pickle=False) as n:
        if (w['rgb'].shape!=(960,1280,3) or w['depth'].shape!=(960,1280)
                or n['rgb'].shape!=(1920,2560,3) or n['measured'].shape!=(1920,2560)
                or not np.array_equal(n['measured'],n['depth'])
                or abs(w['hfov_rad'].item()-math.radians(70))>1e-6
                or abs(n['hfov_rad'].item()-math.radians(20))>1e-6
                or not all(np.array_equal(w[k],n[k]) for k in ('cam_R','cam_t'))):
            raise ValueError('changed pair optics or mismatched camera')
        pose = tuple(n[k].tolist() for k in ('cam_R','cam_t'))
    return files[1],pose


def predict(out,frames):
    r,_,identity = seal(out)
    results = []
    for e in event(r,'slip_optical_pair'):
        f,pose = check_pair(frames/ID,e)
        try:
            v,g = analyze(f,9)
        except ValueError as err:
            if str(err)!='missing expected same-scene row evidence':
                raise
            with np.load(f,allow_pickle=False) as z:
                v = native.measure(z['rgb'],z['measured'],far=z['far'].item(),sigma=0.)
            g = None
        results.append(dict(phase=e['phase'],tick=e['tick'],narrow_sha256=e['narrow_sha256'],
                            verdict=v['verdict'],prefix_mm=v['prefix_mm'],reason=v['reason'],pose=pose,
                            rows=v['rows'],row9_geometry=None if g is None else {
                                k:g[k] for k in ('registered_hull','entire_bank_crop','native_both_patches')}))
    write(out/'predictions.json',dict(identity=identity,exposures=results))


def score(out,frames):
    r,plan,identity = seal(out)
    p = out/'predictions.json'
    prediction = load(p)
    if prediction['identity']!=identity:
        raise ValueError('unsealed lateral predictions')
    old = load(REF/'slip_regrasp.json')
    orig_pairs = event(old,'slip_optical_pair')
    end = orig_pairs[-1]['tick']
    old_events = old['events']
    identical = (r['events'][:len(old_events)]==old_events and
                 [o for o in r['observations'] if o['tick']<=end]==old['observations'] and
                 [t for t in r['log'] if t['world_tick']<end]==old['log'][:-1] and
                 all(r[k]==old[k] for k in ('scenario','config','controller_sha256','strict_truth')))
    for e in old_events:
        files = [('file','frame_sha256')] if e['event'] in ('guided_prefix_review','retained_coded_exposure') else []
        if e['event']=='terminal_trace_estimate':
            files = [('file','sha256')]
        if e['event']=='slip_optical_pair':
            files = [(k,k+'_sha256') for k in ('wide','narrow')]
        for k,h in files:
            for run in (ID,PRIOR):
                verify(frames/run,e[k],e[h])
    for e in orig_pairs:
        for folder in (REF,out):
            verify(folder,e['structure'],e['structure_sha256'])
    pairs = event(r,'slip_optical_pair')
    after = r['events'][len(old_events):]
    probe = event(r,'slip_lateral_attempt')
    command = [e for e in after if e['event']=='closed_active_look']
    capture = [e for e in pairs if e['phase']=='lateral']
    predictions = prediction['exposures']
    if [(e['phase'],e['tick'],e['narrow_sha256']) for e in predictions]!=[
            (e['phase'],e['tick'],e['narrow_sha256']) for e in pairs]:
        raise ValueError('prediction schedule changed')
    base = next((e for e in predictions if e['phase']=='entrance'),None)
    new = next((e for e in predictions if e['phase']=='lateral'),None)
    geo = None if new is None else new['row9_geometry']
    before,edges = structure(verify(REF,old['structure_file'],old['structure_sha256']))
    final,current = structure(verify(out,r['structure_file'],r['structure_sha256']))
    structural_match = np.array_equal(edges,current)
    for e in pairs:
        label,z = structure(verify(out,e['structure'],e['structure_sha256']))
        structural_match = structural_match and label==before and np.array_equal(z,edges)
    extra = [e for e in after if e['event']=='guided_prefix_review']
    checks = dict(
        inherited_acquisition_exact=identical,
        sole_guarded_camera_attempt=bool(len(probe)==len(command)==1 and probe[0]['accepted'] and command[0]['accepted']
            and probe[0]['target']==command[0]['target']==plan['target'] and probe[0]['tick']==command[0]['tick']==end
            and probe[0]['attempts_before']==old['attempts_camera']==plan['camera_attempts_before']
            and probe[0]['attempts_after']==r['attempts_camera']==old['attempts_camera']+1<=plan['camera_limit']),
        current_closed_pair_at_new_pose=bool(base and new and len(capture)==len(extra)==1
            and new['pose']!=base['pose'] and new['tick']>base['tick']
            and extra[0]['physically_closed'] and extra[0]['tick']==new['tick']
            and extra[0]['noise_sigma_m']==0. and extra[0]['frame_sha256']==new['narrow_sha256']),
        clean_unchanged_structure=bool(not r['error'] and not r['cleanup_error'] and not event(r,'perception_error')
            and all(not o['faults'] and not o['torn'] for o in r['observations']) and structural_match
            and final==before=={'prefix_rows':8,'farthest_row_end':9}),
        no_cutter_commands_after_original_pair=bool(r.get('actual_closed') and not r.get('actual_ready')
            and r.get('final_state')=='FAILED' and not any(e['event'] in (
                'entry_bin_advance','closure','guided_v2_segment','guided_v2_withdrawal','guided_v2_resume',
                'guided_v2_optical') for e in after)),
        row9_two_face_continuity=bool(geo and geo['registered_hull']['combined_components']),
        lateral_reads_below_8=bool(new and (new['verdict'],new['prefix_mm'])==('BELOW',8)),
        no_wrong_target=all(e['verdict']!='TARGET' for e in predictions),
    )
    decision = dict(identity=identity,predictions_sha256=digest(p),checks=checks,passed=all(checks.values()),
                    original_entrance=base,lateral=new,attempts=probe,structure=final,
                    reason=r['error'] or r.get('reason'),authorizes_motion=False,changes_prior_acceptance=False)
    write(out/'decision.json',decision)
    print(checks)
    if new is not None:
        print(new['verdict'],new['prefix_mm'],new['reason'],geo)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('predict','score'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=Path,required=True)
    a = p.parse_args()
    (predict if a.phase=='predict' else score)(a.out,a.frames)


if __name__=='__main__':
    main()
