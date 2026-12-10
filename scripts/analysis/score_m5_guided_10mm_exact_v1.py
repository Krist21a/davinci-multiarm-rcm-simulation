"""Freeze exact-target optical predictions before scoring physical 10 mm coverage."""
import argparse
from pathlib import Path

import numpy as np

import score_m5_guided_benchmark_v2 as nominal
from replay_cell_v2 import ROOT, digest, load, material_state, write
from replay_m5_guided_reverse_v1 import events

SPEC = ROOT/'config/task/m5_guided_10mm_exact_v1.json'


def registration(folder):
    lock, raw = folder/'registration.json',folder/'nominal.json'
    reg = load(lock)
    if (reg['policy']!=load(SPEC)['id'] or load(raw)['registration_sha256']!=digest(lock)
            or any(digest(ROOT/k)!=v for k,v in reg['sources'].items())):
        raise ValueError('unregistered or modified exact control')
    return dict(registration_sha256=digest(lock),run_sha256=digest(raw),
                scorer_sha256=digest(Path(__file__)),replay_sha256=digest(Path(nominal.__file__)))


def predict(folder,frames):
    previous = nominal.registration
    try:
        nominal.registration = registration
        nominal.predict(folder,frames)
    finally:
        nominal.registration = previous


def score(folder):
    p = folder/'predictions.json'
    pred,r = load(p),load(folder/'nominal.json')
    if pred['registration']!=registration(folder):
        raise ValueError('unsealed exact control')
    plan = load(SPEC)
    obs = r['observations']
    last = obs[-1] if obs else {}
    get = lambda event: events(r,event)
    cuts,reacq,reads,park,cap = (get(event) for event in (
        'closure','post_closure_reacquired','guided_v2_optical','guided_v2_withdrawal','guided_visual_cap'))
    below,target = reads if len(reads)==2 else ({},{})
    stop = target.get('tick') if target.get('verdict')=='TARGET' else None
    held = [o['cut_length_m'] for o in obs if stop is not None and o['tick']>=stop]
    state = None
    if r.get('structure_file'):
        f = folder/'terminal_structure.npz'
        if f.name!=r['structure_file'] or digest(f)!=r['structure_sha256']:
            raise ValueError('unsealed structural sample')
        with np.load(f,allow_pickle=False) as z:
            s = material_state(z['edges'])
        state = {k:s[k] for k in ('prefix_rows','farthest_row_end')}
    lim = plan['absolute_limit_m']
    cut = r['config']['cut']
    purposes = r.get('truth_purposes',{})
    checks = dict(
        exact_target_original_ceiling=(cut['length_m']==lim==.010 and cut['max_overcut_m']==0.
            and cut['advance_m']==.003),
        no_runtime_fault_tear_or_overcut=bool(obs and not r['error'] and not r['cleanup_error']
            and not get('perception_error') and all(not o['torn'] and not o['faults']
            and 0<=o['cut_length_m']<=lim+1e-12 for o in obs)),
        three_guarded_closures_and_fresh_slit=bool(stop is not None and len(cuts)==len(reacq)==3
            and all(a['direct_front'] and a['scissors_valid'] and a['fix_age']==0
            and a['tick']<b['tick']<(cuts[i+1]['tick'] if i<2 else stop)
            for i,(a,b) in enumerate(zip(cuts,reacq,strict=True)))),
        visual_remainder_with_original_sweep=bool(len(cap)==1 and cap[0]['accepted']
            and below.get('verdict')=='BELOW' and type(below.get('prefix_mm')) is int
            and 1<=below['prefix_mm']<=8 and len(cuts)==3
            and cuts[1]['tick']<below['tick']<cap[0]['tick']<cuts[2]['tick']
            and abs(cap[0]['cap_m']-(lim-.001*below['prefix_mm']))<1e-12
            and any(s['tick']==cap[0]['tick'] and s['reserve_m']==.00015
                and .0002<=s['commanded_m']<=cap[0]['limited_m']<=.003
                and s['commanded_m']<=s['native_budget_m']-.00015+1e-12
                for s in get('advance_reserve'))),
        same_frame_live_target_10=bool(stop is not None and target['prefix_mm']==10 and len(cuts)==3
            and cuts[-1]['tick']<stop and pred['same_camera'] and len(pred['optics'])==len(reads)==2
            and all(x['matches_live'] and x['frame_sha256']==y['frame_sha256'] and x['tick']==y['tick']
                for x,y in zip(pred['optics'],reads,strict=True))),
        independent_10_no_post_target_growth=bool(state and state['prefix_rows']==state['farthest_row_end']==10
            and obs and obs[0]['cut_length_m']==0 and len(held)>=2 and len(set(held))==1
            and abs(held[0]-lim)<1e-12 and r.get('strict_truth') and set(purposes)<=nominal.PURPOSES
            and purposes.get('scoring',{}).get('constraints')==1),
        one_guarded_closed_ready=bool(stop is not None and r.get('final_state')=='DONE'
            and len(park)==1 and park[0]['tick']==stop and park[0]['accepted']
            and not park[0]['ready_before'] and park[0]['ready_after'] and park[0]['closed_after']
            and r.get('actual_closed') and r.get('actual_ready') and last['tick']>stop),
    )
    result = dict(passed=all(checks.values()),checks=checks,predictions_sha256=digest(p),
                  terminal_structure=state,actual_m=last.get('cut_length_m'),final_state=r.get('final_state'),
                  reason=r['error'] or r.get('reason'),actual_closed=r.get('actual_closed'),
                  actual_ready=r.get('actual_ready'),closure_ticks=[a['tick'] for a in cuts],
                  reacquisition_ticks=[a['tick'] for a in reacq],readings=reads,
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
