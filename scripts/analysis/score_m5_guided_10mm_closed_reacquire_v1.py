"""Add exact-prefix and bounded recovery checks to the frozen exact-target score."""
import argparse
from pathlib import Path

import score_m5_guided_10mm_exact_v1 as exact
from replay_cell_v2 import ROOT, digest, load, write
from replay_m5_guided_reverse_v1 import events

SPEC = ROOT/'config/task/m5_guided_10mm_closed_reacquire_v1.json'
EXACT = ROOT/'validation/task/m5_guided_10mm_exact_v1'


def qualify(folder):
    r,ref = load(folder/'nominal.json'),load(EXACT/'nominal.json')
    plan = load(SPEC)
    recoveries = events(r,'exact_closed_slit_recovery')
    trial = recoveries[0] if len(recoveries)==1 else {}
    stop = trial.get('start_tick',ref['observations'][-1]['tick'])
    def prefix(records,key):
        return [p for p in records[key] if p['tick']<=stop]
    def closure_path(records,event):
        return [p for p in events(records,event) if p['tick']<=stop]
    path_events = ('closure','advance_reserve','guided_v2_camera','guided_v2_segment',
                   'guided_v2_optical','guided_visual_cap')
    # The new recovery action itself is at the anchor tick, not part of the original approach.
    got = {k:[e for e in closure_path(r,k) if e.get('phase')!='slit_reacquire'] for k in path_events}
    matched = (prefix(r,'observations')==prefix(ref,'observations')
               and got=={k:closure_path(ref,k) for k in path_events})
    segments = [e for e in events(r,'guided_v2_segment') if e['phase']=='slit_reacquire']
    same_ceiling = r['config']['cut']==ref['config']['cut']
    bounded = bool(trial and len(segments)==1 and segments[0]['tick']==stop
                   and segments[0]['accepted'] and trial['accepted'] and trial['tick']>stop
                   and 0<trial['distance_m']<=plan['recovery_max_backoff_m']
                   and any(e['tick']==trial['tick'] for e in events(r,'post_closure_reacquired')))
    no_camera_move = all(e['action']=='reuse' for e in events(r,'guided_v2_camera') if e['tick']>=stop)
    result = dict(passed=bool(load(folder/'decision.json')['passed'] and matched and same_ceiling
                              and bounded and no_camera_move),
                  scorer_sha256=digest(Path(__file__)),base_decision_sha256=digest(folder/'decision.json'),
                  reference_decision_sha256=digest(EXACT/'decision.json'),
                  matched_approach_through_first_missing_view=matched,same_ceiling=same_ceiling,
                  single_guarded_fresh_reacquisition=bounded,no_camera_move_during_recovery=no_camera_move,
                  recovery=trial,disturbances_tested=False)
    write(folder/'recovery_gate.json',result)
    print(result,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=Path)
    a = p.parse_args()
    original = exact.SPEC
    try:
        exact.SPEC = SPEC
        if a.stage=='predict':
            if a.frames is None:
                p.error('--frames required')
            exact.predict(a.out,a.frames)
        else:
            exact.score(a.out)
            qualify(a.out)
    finally:
        exact.SPEC = original


if __name__=='__main__':
    main()
