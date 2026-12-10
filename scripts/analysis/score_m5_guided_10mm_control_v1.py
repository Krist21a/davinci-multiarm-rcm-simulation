"""Seal measured predictions, then grade the isolated actual 10 mm candidate."""
import argparse
from pathlib import Path

import numpy as np

import score_m5_guided_benchmark_v2 as nominal
from replay_cell_v2 import ROOT, digest, load, material_state, write
from replay_m5_guided_reverse_v1 import events

SPEC = ROOT/'config/task/m5_guided_10mm_control_v1.json'


def registration(folder):
    lock = folder/'registration.json'
    run = folder/'nominal.json'
    reg = load(lock)
    if (reg['policy']!=load(SPEC)['id'] or load(run)['registration_sha256']!=digest(lock)
            or any(digest(ROOT/k)!=v for k,v in reg['sources'].items())):
        raise ValueError('unregistered control or changed source')
    return dict(registration_sha256=digest(lock),run_sha256=digest(run),scorer_sha256=digest(Path(__file__)),
                optical_replay_sha256=digest(Path(nominal.__file__)))


def predict(folder,frames):
    previous = nominal.registration
    try:
        nominal.registration = registration
        nominal.predict(folder,frames)
    finally:
        nominal.registration = previous


def score(folder):
    path = folder/'predictions.json'
    p,r = load(path),load(folder/'nominal.json')
    if p['registration']!=registration(folder):
        raise ValueError('unsealed optical readings')
    plan = load(SPEC)
    get = lambda n: events(r,n)
    cuts,reacq,optics,park,cap,limited = (get(n) for n in (
        'closure','post_closure_reacquired','guided_v2_optical','guided_v2_withdrawal',
        'control_second_advance_cap','guided_visual_cap'))
    obs = r['observations']
    stop = optics[-1] if optics and optics[-1]['verdict']=='TARGET' else None
    held = [o['cut_length_m'] for o in obs if stop and o['tick']>=stop['tick']]
    state = None
    if r.get('structure_file'):
        f = folder/'terminal_structure.npz'
        if f.name!=r['structure_file'] or digest(f)!=r['structure_sha256']:
            raise ValueError('unsealed control structure')
        with np.load(f,allow_pickle=False) as z:
            s = material_state(z['edges'])
        state = {k:s[k] for k in ('prefix_rows','farthest_row_end')}
    below = optics[0] if optics and optics[0]['verdict']=='BELOW' else None
    bounded_second = [s for s in get('advance_reserve')
                      if any(c['tick']==s['tick'] for c in cap) and s['commanded_m'] is not None]
    purposes = r.get('truth_purposes',{})
    checks = dict(
        no_run_or_safety_error=bool(not r['error'] and not r['cleanup_error'] and obs
            and not get('perception_error') and all(not o['torn'] and not o['faults']
            and 0<=o['cut_length_m']<=.010+1e-12 for o in obs)),
        guarded_three_closures=bool(len(cuts)==len(reacq)==plan['maximum_closures'] and stop and all(
            e['direct_front'] and e['scissors_valid'] and e['fix_age']==0
            and e['tick']<a['tick']<(cuts[i+1]['tick'] if i+1<len(cuts) else stop['tick'])
            for i,(e,a) in enumerate(zip(cuts,reacq,strict=True)))),
        registered_second_cap=bool(len(cap)==len(bounded_second)==1 and len(cuts)>=2
            and cuts[0]['tick']<cap[0]['tick']<cuts[1]['tick']
            and 0<bounded_second[0]['commanded_m']<=cap[0]['limited_m']<=plan['second_advance_cap_m']
            and bounded_second[0]['reserve_m']==.00015
            and bounded_second[0]['commanded_m']<=bounded_second[0]['native_budget_m']-.00015+1e-12),
        live_below_then_measured_target_10=bool(len(optics)==len(p['optics'])==2 and p['same_camera']
            and stop and stop['prefix_mm']==10 and below and type(below['prefix_mm']) is int
            and 1<=below['prefix_mm']<=8 and len(cuts)==3
            and cuts[1]['tick']<below['tick']<cuts[2]['tick']<stop['tick']
            and len(limited)==1 and below['tick']<limited[0]['tick']<cuts[2]['tick']
            and abs(limited[0]['cap_m']-(.009-.001*below['prefix_mm']))<=1e-12
            and all(a['matches_live'] and a['tick']==b['tick'] and a['frame_sha256']==b['frame_sha256']
                for a,b in zip(p['optics'],optics,strict=True))),
        independent_10_mm_and_no_growth=bool(state and state['prefix_rows']==state['farthest_row_end']==10
            and obs and obs[0]['cut_length_m']==0. and len(held)>=2 and len(set(held))==1
            and abs(held[0]-.010)<=1e-12 and r.get('strict_truth')
            and set(purposes)<=nominal.PURPOSES and purposes.get('scoring',{}).get('constraints')==1),
        guarded_closed_ready=bool(stop and len(park)==1 and r.get('final_state')=='DONE'
            and park[0]['tick']==stop['tick'] and park[0]['accepted'] and not park[0]['ready_before']
            and park[0]['ready_after'] and park[0]['closed_after'] and r.get('actual_closed')
            and r.get('actual_ready') and obs and obs[-1]['tick']>stop['tick']),
    )
    result = dict(passed=all(checks.values()),checks=checks,predictions_sha256=digest(path),
                  actual_m=obs[-1]['cut_length_m'] if obs else None,terminal_structure=state,
                  final_state=r.get('final_state'),reason=r['error'] or r.get('reason'),
                  actual_closed=r.get('actual_closed'),actual_ready=r.get('actual_ready'),
                  closure_ticks=[e['tick'] for e in cuts],second_advance=bounded_second,readings=optics,
                  withdrawal=park,disturbances_tested=False)
    write(folder/'decision.json',result)
    print(result,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=Path)
    a = p.parse_args()
    if a.stage=='predict':
        if a.frames is None:
            p.error('--frames required')
        predict(a.out,a.frames)
    else:
        score(a.out)


if __name__=='__main__':
    main()
