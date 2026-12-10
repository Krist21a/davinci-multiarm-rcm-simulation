"""Seal current optical readouts, then verify the independent exact-10-mm endpoint."""
import argparse
from pathlib import Path

import numpy as np

import score_m5_guided_10mm_optical_v1 as optical
from replay_cell_v2 import DATA, ROOT, digest, load, material_state, write
from replay_m5_guided_reverse_v1 import events
from score_m5_guided_closed_loop_nominal_v1 import PURPOSES
from m5_guided_bank_corridor_v3 import measure

SPEC = ROOT/'config/task/m5_guided_10mm_terminal_online_v1.json'
CAPTURE = DATA/'m5_guided_10mm_optical_capture_v1'


def registration(out):
    run,lock = out/'nominal.json',out/'registration.json'
    plan,r = load(SPEC),load(lock)
    if (r['policy']!=plan['id'] or load(run)['registration_sha256']!=digest(lock)
            or digest(CAPTURE/'decision.json')!=plan['optics_decision_sha256']
            or any(digest(ROOT/k)!=v for k,v in r['sources'].items())):
        raise ValueError('unregistered online exact control')
    return dict(run_sha256=digest(run),registration_sha256=digest(lock),scorer_sha256=digest(Path(__file__)),
                paired_replay_sha256=digest(Path(optical.__file__)))


def predict(out,frames):
    original = optical.registration
    try:
        optical.registration = registration
        optical.predict(out,frames)
    finally:
        optical.registration = original
    paired = out/'predictions.json'
    r = load(out/'nominal.json')
    live = []
    for e in events(r,'guided_v2_optical'):
        archive = frames/e['file']
        if (archive.name!=e['file'] or digest(archive)!=e['frame_sha256']
                or e['sigma']!=r['config']['perception']['depth_noise_m']):
            raise ValueError('live exposure drift')
        with np.load(archive,allow_pickle=False) as f:
            z,rgb = f['measured'],f['rgb']
            if (rgb.shape!=(1920,2560,3) or rgb.dtype!=np.uint8 or z.shape!=rgb.shape[:2]
                    or abs(f['hfov_rad'].item()-np.deg2rad(20))>1e-6):
                raise ValueError('unexpected optics')
            verdict = measure(rgb,z,far=f['far'].item(),sigma=e['sigma'])
        live.append(dict(frame_sha256=e['frame_sha256'],tick=e['tick'],sigma=e['sigma'],
                         verdict=verdict['verdict'],prefix_mm=verdict['prefix_mm']))
    write(out/'live_replay.json',dict(registration=registration(out),
                                     paired_predictions_sha256=digest(paired),rows=live))


def score(out):
    pair_path,live_path = out/'predictions.json',out/'live_replay.json'
    p,l,r = load(pair_path),load(live_path),load(out/'nominal.json')
    reg = registration(out)
    if not (p['registration']==l['registration']==reg and l['paired_predictions_sha256']==digest(pair_path)):
        raise ValueError('optical readings not sealed')
    ref = load(CAPTURE/'nominal.json')
    get = lambda e: events(r,e)
    cuts,reacq,live,park,pairs = (get(e) for e in (
        'closure','post_closure_reacquired','guided_v2_optical','guided_v2_withdrawal','ten_mm_optical_pair'))
    stop = live[-1]['tick'] if live and live[-1]['verdict']=='TARGET' else None
    cutoff = pairs[-1]['tick'] if pairs else ref['observations'][-1]['tick']
    events_for_paths = ('closure','advance_reserve','guided_visual_cap','guided_v2_segment','guided_v2_camera')
    matched = (
        [o for o in r['observations'] if o['tick']<=cutoff]==[o for o in ref['observations'] if o['tick']<=cutoff]
        and all(get(e)==events(ref,e) for e in events_for_paths))
    last = r['observations'][-1] if r['observations'] else {}
    path_roots = [(a['structure'],a['structure_sha256']) for a in pairs]
    if r.get('structure_file'):
        path_roots.append((r['structure_file'],r['structure_sha256']))
    edges, states = [],[]
    for name,sha in path_roots:
        f = out/name
        if f.name!=name or digest(f)!=sha:
            raise ValueError('unsealed structural sample')
        with np.load(f,allow_pickle=False) as z:
            edges.append(z['edges'])
        s = material_state(edges[-1])
        states.append(dict(prefix_rows=s['prefix_rows'],farthest_row_end=s['farthest_row_end']))
    same = len(edges)==4 and all(np.array_equal(edges[0],e) for e in edges[1:])
    held = [o['cut_length_m'] for o in r['observations'] if stop is not None and o['tick']>=stop]
    rev = [e for e in get('guided_v2_segment') if e['phase'].startswith('optical_reverse_')]
    c = r['config']['cut']
    checks = dict(
        no_runtime_fault_tear_or_overcut=bool(r['observations'] and not r['error'] and not r['cleanup_error']
            and not get('perception_error') and c['length_m']==.010 and c['max_overcut_m']==0.
            and all(not o['faults'] and not o['torn'] and 0<=o['cut_length_m']<=.010+1e-12
                    for o in r['observations'])),
        three_guarded_closures_matched_to_capture=bool(matched and len(cuts)==3
            and all(e['direct_front'] and e['scissors_valid'] and e['fix_age']==0 for e in cuts)
            and len(reacq)>=2 and all(cuts[i]['tick']<a['tick']<cuts[i+1]['tick']
                                     for i,a in enumerate(reacq[:2]))),
        fixed_camera_and_guarded_closed_reverse=bool(
            len(rev)==3 and all(e['accepted'] for e in rev)
            and [e['phase'] for e in rev]==['optical_reverse_first','optical_reverse_rest','optical_reverse_rest']
            and len(cuts)==3 and [e['phase'] for e in pairs]==list(optical.PHASES)
            and cuts[-1]['tick']<pairs[0]['tick']==rev[0]['tick']<pairs[1]['tick']==rev[1]['tick']
            <rev[2]['tick']<pairs[2]['tick'] and
            len(p['rows'])==3 and all(x['same_camera'] and x['tick']==a['tick']
                                       for x,a in zip(p['rows'],pairs,strict=True))
            and r.get('attempts_camera')==ref.get('attempts_camera')),
        live_below_and_only_entrance_target_10=bool(
            len(live)==len(l['rows'])==2 and len(cuts)==3 and len(pairs)==3
            and (live[0]['verdict'],live[0]['prefix_mm'])==('BELOW',7)
            and (live[1]['verdict'],live[1]['prefix_mm'])==('TARGET',10)
            and cuts[1]['tick']<live[0]['tick']<cuts[2]['tick']<stop==pairs[2]['tick']
            and live[1]['frame_sha256']==pairs[2]['narrow_sha256']
            and all(all(a[k]==b[k] for k in ('verdict','prefix_mm','tick','frame_sha256','sigma'))
                    for a,b in zip(live,l['rows'],strict=True))),
        independent_10_same_structure_through_ready=bool(
            same and all(s==dict(prefix_rows=10,farthest_row_end=10) for s in states)
            and len(held)>=2 and all(abs(d-.010)<1e-12 for d in held)
            and r.get('strict_truth') and set(r.get('truth_purposes',{}))<=PURPOSES
            and r['truth_purposes'].get('scoring',{}).get('constraints')==4),
        unique_current_guarded_closed_withdrawal=bool(
            stop is not None and len(park)==1 and park[0]['tick']==stop and park[0]['accepted']
            and not park[0]['ready_before'] and park[0]['ready_after'] and park[0]['closed_after']
            and r.get('actual_closed') and r.get('actual_ready') and r.get('final_state')=='DONE'
            and last['tick']>stop),
    )
    d = dict(passed=all(checks.values()),checks=checks,live_replay_sha256=digest(live_path),
             paired_predictions_sha256=digest(pair_path),matched_capture_approach=matched,
             constraints_unchanged_through_ready=same,states=states,closures=[e['tick'] for e in cuts],
             actual_closed=r.get('actual_closed'),actual_ready=r.get('actual_ready'),
             final_m=last.get('cut_length_m'),final_state=r.get('final_state'),withdrawal=park,
             online_optics=live,wide_entrance_state=pairs[-1]['wide_state'] if pairs else None,
             disturbances_tested=False)
    write(out/'decision.json',d)
    print(d,flush=True)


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
