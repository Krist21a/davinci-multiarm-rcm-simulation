"""Seal visual replay, then grade the first advance and full slip endpoint separately."""
import argparse
from pathlib import Path

import numpy as np

from replay_cell_v2 import ROOT, digest, load, material_state, write
from m5_guided_bank_corridor_v3 import measure
from score_m5_guided_closed_loop_nominal_v1 import PURPOSES

ID = 'm5_guided_entry_bin_slip_live_v1'
SPEC = ROOT/f'config/task/{ID}.json'
CASE = 'slip_regrasp'


def seal(out):
    file,reg = out/(CASE+'.json'),out/'registration.json'
    plan,lock,r = load(SPEC),load(reg),load(file)
    if (lock['policy']!=ID or r['registration_sha256']!=digest(reg)
            or (r['case'],r['scenario'],r['config']['perception']['depth_noise_m'])!=(CASE,CASE,0.)
            or any(digest(ROOT/k)!=v for k,v in (lock['sources']|plan['pins']).items())):
        raise ValueError('unregistered slip probe')
    return r,dict(report_sha256=digest(file),registration_sha256=digest(reg),scorer_sha256=digest(Path(__file__)))


def events(r,name):
    return [e for e in r['events'] if e['event']==name]


def predict(out,frames):
    r,identity = seal(out)
    optics = []
    for e in events(r,'guided_v2_optical'):
        f = frames/e['file']
        if f.name!=e['file'] or digest(f)!=e['frame_sha256'] or e['sigma']!=0.:
            raise ValueError('unsealed measured image')
        with np.load(f,allow_pickle=False) as z:
            rgb,depth = z['rgb'],z['measured']
            if (rgb.shape!=(1920,2560,3) or rgb.dtype!=np.uint8 or depth.shape!=rgb.shape[:2]
                    or abs(z['hfov_rad'].item()-np.deg2rad(20))>1e-6 or not np.array_equal(depth,z['depth'])):
                raise ValueError('unexpected optics or noise')
            verdict = measure(rgb,depth,far=z['far'].item(),sigma=e['sigma'])
        optics.append(dict(tick=e['tick'],sha256=e['frame_sha256'],verdict=verdict['verdict'],
                           prefix_mm=verdict['prefix_mm'],reason=verdict['reason']))
    write(out/'predictions.json',dict(identity=identity,optics=optics))


def score(out):
    r,identity = seal(out)
    p = out/'predictions.json'
    predicted = load(p)
    if predicted['identity']!=identity:
        raise ValueError('unsealed optical replay')
    get = lambda e:events(r,e)
    obs = r['observations']
    by_tick = {o['tick']:o for o in obs}
    cuts,slit,adv,live,park,slip = (get(n) for n in ('closure','post_closure_reacquired','entry_bin_advance',
                                                       'guided_v2_optical','guided_v2_withdrawal','slip'))
    post_adv,post_cuts,post_slit = ([e for e in rows if e['tick']>13] for rows in (adv,cuts,slit))
    first = post_adv[0] if post_adv else None
    c = r['config']
    arm = c['roles']['retract_primary']
    held = lambda tick:by_tick.get(tick,{}).get('grasped',{}).get(arm,0)
    regained = [t for t in r['log'] if t.get('frm')=='RELOCALIZE' and t.get('to')=='RESUME'
                and t['world_tick']>13 and t['reason'].startswith('regrasped')]
    align = [t for t in r['log'] if t.get('frm')=='ALIGN' and t.get('to')=='CUT' and t['world_tick']>13]
    exercised = bool(len(slip)==1 and slip[0]['tick']==13 and slip[0]['arm']==arm and 13 in by_tick
                     and held(12)>=c['grasp']['min_nodes'] and held(13)==0 and regained and align
                     and regained[0]['world_tick']<align[0]['world_tick']
                     and held(align[0]['world_tick'])>=c['grasp']['min_nodes'])
    clean = bool(obs and not r['error'] and not r['cleanup_error'] and not get('perception_error')
                 and all(not o['faults'] and not o['torn'] and 0<=o['cut_length_m']<=.010+1e-12 for o in obs))
    direct = lambda e: e['direct_front'] and e['scissors_valid'] and e['fix_age']==0
    first_good = bool(clean and exercised and first and first['accepted'] and post_cuts and post_slit
                      and align[0]['world_tick']<first['tick']<post_cuts[0]['tick']<post_slit[0]['tick']
                      and (len(post_adv)<2 or post_slit[0]['tick']<post_adv[1]['tick'])
                      and direct(post_cuts[0]) and by_tick[post_cuts[0]['tick']]['cut_site_visible']
                      and by_tick[post_cuts[0]['tick']]['scissors_visible'])
    stop = live[-1] if live and live[-1]['verdict']=='TARGET' else None
    state = None
    if r.get('structure_file'):
        f = out/'slip_regrasp_structure.npz'
        if f.name!=r['structure_file'] or digest(f)!=r['structure_sha256']:
            raise ValueError('unsealed structural result')
        with np.load(f,allow_pickle=False) as z:
            a = material_state(z['edges'])
        state = {k:a[k] for k in ('prefix_rows','farthest_row_end')}
    after = [o for o in obs if stop and o['tick']>=stop['tick']]
    checks = dict(
        first_advance_current_closure_and_reacquisition=first_good,
        strict_and_in_original_budget=bool(r.get('strict_truth') and set(r['truth_purposes'])<=PURPOSES
            and r['truth_purposes'].get('scoring',{}).get('constraints')==1
            and r.get('attempts_camera',4)<=c['budgets']['camera_adjust_attempts']==3),
        all_guarded_closures_and_current_slit=bool(stop and cuts and len(cuts)==len(slit) and all(
            direct(e) and e['tick']<a['tick']<(cuts[i+1]['tick'] if i+1<len(cuts) else stop['tick'])
            for i,(e,a) in enumerate(zip(cuts,slit,strict=True)))),
        live_optics_with_measured_replay=bool(stop and len(live)==len(predicted['optics'])
            and all(e['tick']==a['tick'] and e['frame_sha256']==a['sha256']
                    and (e['verdict'],e['prefix_mm'])==(a['verdict'],a['prefix_mm'])
                    and e['verdict'] in ('BELOW','TARGET') and type(e['prefix_mm']) is int
                    and abs(by_tick[e['tick']]['cut_length_m']-.001*e['prefix_mm'])<1e-12
                    for e,a in zip(live,predicted['optics'],strict=True))),
        actual_endpoint_and_no_growth=bool(stop and state and stop['prefix_mm']==state['prefix_rows'] in (9,10)
            and state['farthest_row_end']<=10 and obs and obs[0]['cut_length_m']==0 and len(after)>=2
            and all(abs(o['cut_length_m']-.001*state['prefix_rows'])<1e-12 for o in after)),
        one_closed_ready_withdrawal=bool(stop and len(park)==1 and park[0]['tick']==stop['tick']
            and park[0]['accepted'] and not park[0]['ready_before'] and park[0]['ready_after']
            and park[0]['closed_after'] and r.get('actual_closed') and r.get('actual_ready')
            and r.get('final_state')=='DONE' and obs[-1]['tick']>stop['tick']),
    )
    status = dict(first_advance_passed=first_good,passed=all(checks.values()),checks=checks,
                  predictions_sha256=digest(p),slip_and_regrasp_observed=exercised,final_state=r.get('final_state'),
                  reason=r['error'] or r.get('reason'),first_post_slip_advance=first,
                  length_at_slip_m=by_tick.get(13,{}).get('cut_length_m'),closures=[e['tick'] for e in cuts],
                  reacquisitions=[e['tick'] for e in slit],actual_closed=r.get('actual_closed'),
                  actual_ready=r.get('actual_ready'),camera_attempts=r.get('attempts_camera'),structure=state,
                  readings=live,withdrawal=park,original_matrix_replaced=False)
    write(out/'decision.json',status)
    print(status,flush=True)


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
