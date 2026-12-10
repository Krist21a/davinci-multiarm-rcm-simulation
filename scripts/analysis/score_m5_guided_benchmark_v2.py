"""Seal v2's measured nominal certificate replays and qualify the recorded run."""
import argparse
from pathlib import Path

import numpy as np

from replay_cell_v2 import ROOT, digest, load, material_state, write
from replay_m5_guided_reverse_v1 import events
from score_m5_guided_closed_loop_nominal_v1 import PURPOSES
from m5_guided_bank_corridor_v3 import measure


def registration(folder):
    cfg = ROOT/'config/task/m5_guided_benchmark_v2.json'
    p = folder/'registration.json'
    plan, reg = load(cfg),load(p)
    if reg['policy']!=plan['id'] or any(digest(ROOT/k)!=v for k,v in reg['sources'].items()):
        raise ValueError('registered nominal sources changed')
    run = folder/'nominal.json'
    if load(run)['registration_sha256']!=digest(p):
        raise ValueError('unregistered nominal report')
    return dict(registration_sha256=digest(p),nominal_sha256=digest(run),
                scorer_sha256=digest(Path(__file__)))


def predict(folder, frames):
    seal = registration(folder)
    r = load(folder/'nominal.json')
    optics, camera = [],[]
    for e in events(r,'guided_v2_optical'):
        f = frames/e['file']
        if f.name!=e['file'] or digest(f)!=e['frame_sha256']:
            raise ValueError('sealed frame changed')
        with np.load(f,allow_pickle=False) as a:
            rgb,z = a['rgb'],a['measured']
            if (rgb.dtype!=np.uint8 or rgb.shape!=(1920,2560,3) or z.shape!=rgb.shape[:2]
                    or abs(a['hfov_rad'].item()-np.deg2rad(20))>1e-6
                    or e['sigma']!=r['config']['perception']['depth_noise_m']):
                raise ValueError('wrong optics or noise')
            camera.append([a[k] for k in ('cam_R','cam_t','hfov_rad','focal','far')])
            reading = measure(rgb,z,far=a['far'].item(),sigma=e['sigma'])
        optics.append(dict(tick=e['tick'],frame_sha256=e['frame_sha256'],reading=reading,
                           matches_live=all(reading[k]==e[k] for k in ('verdict','prefix_mm'))))
    same_camera = len(camera)==2 and all(np.array_equal(a,b) for a,b in zip(*camera,strict=True))
    write(folder/'predictions.json',dict(registration=seal,optics=optics,same_camera=same_camera))


def score(folder):
    seal = folder/'predictions.json'
    p,r = load(seal),load(folder/'nominal.json')
    if registration(folder)!=p['registration']:
        raise ValueError('predictions do not match the registered report')
    get = lambda n: events(r,n)
    obs,cuts,reacq,reads,ready = (r['observations'],get('closure'),get('post_closure_reacquired'),
                                  get('guided_v2_optical'),get('guided_v2_withdrawal'))
    by_tick = {o['tick']:o for o in obs}
    last = obs[-1] if obs else {}
    trace_m = [o['cut_length_m'] for o in obs]
    structure = None
    if r.get('structure_file'):
        f = folder/'terminal_structure.npz'
        if f.name!=r['structure_file'] or digest(f)!=r['structure_sha256']:
            raise ValueError('independent structure changed')
        with np.load(f,allow_pickle=False) as a:
            m = material_state(a['edges'])
        structure = {k:m[k] for k in ('prefix_rows','farthest_row_end')}
    cam,resume,path,cap,sweeps = (get(n) for n in ('guided_v2_camera','guided_v2_resume',
                                'guided_v2_segment','guided_visual_cap','advance_reserve'))
    below,target = reads if len(reads)==2 else ({},{})
    held = [o['cut_length_m'] for o in obs if target and o['tick']>=target['tick']]
    phases = [x['phase'] for x in path]
    purposes = r.get('truth_purposes',{})
    checks = {
        'terminal_closed_and_ready': not r['error'] and not r['cleanup_error'] and
            r.get('final_state')=='DONE' and r.get('actual_closed') and r.get('actual_ready'),
        'strict_scoring': bool(r.get('strict_truth') and set(purposes)<=PURPOSES
                               and purposes.get('scoring',{}).get('constraints')==1),
        'independent_length_and_no_growth': bool(structure and .009<=last.get('cut_length_m',0)<=.010+1e-12
            and structure['prefix_rows']==target.get('prefix_mm') and structure['farthest_row_end']<=10
            and abs(last['cut_length_m']-.001*structure['prefix_rows'])<1e-12
            and trace_m[0]==0 and max(trace_m)<=.010+1e-12 and len(held)>=2 and len(set(held))==1),
        'no_fault_tear_or_perception_error': bool(obs and all(not a['torn'] and not a['faults'] for a in obs)
                                                 and not get('perception_error')),
        'three_guarded_closures_and_reacquisitions': bool(target and len(cuts)==len(reacq)==3 and all(
            a['fix_age']==0 and a['direct_front'] and a['scissors_valid'] and
            a['tick']<b['tick']<(cuts[i+1]['tick'] if i<2 else target['tick'])
            for i,(a,b) in enumerate(zip(cuts,reacq,strict=True)))),
        'fresh_below_and_target': bool(target and len(cuts)==3 and
            (below['verdict'],below['prefix_mm'])==('BELOW',7) and target['verdict']=='TARGET' and
            abs(by_tick[below['tick']]['cut_length_m']-.007)<1e-12 and
            cuts[1]['tick']<below['tick']<cuts[2]['tick']<target['tick'] and
            p['same_camera'] and len(p['optics'])==len(reads) and all(
                a['matches_live'] and a['tick']==b['tick'] and a['frame_sha256']==b['frame_sha256']
                for a,b in zip(p['optics'],reads,strict=True))),
        'closed_path_and_visual_cap': bool(target and len(cuts)==3 and len(cap)==len(resume)==1 and
            phases==['resume']+['clear']*(len(phases)-1) and len(phases)>=2 and
            all(a['accepted'] for a in get('guided_v2_entry')+path) and len(get('guided_v2_entry'))==1 and
            below['tick']==path[0]['tick']<resume[0]['tick']<cap[0]['tick']<cuts[-1]['tick']
            <path[1]['tick']<=path[-1]['tick']<target['tick'] and
            cap[0]['accepted'] and abs(cap[0]['cap_m']-.002)<1e-12 and cap[0]['cap_m']==resume[0]['cap_m'] and
            cap[0]['limited_m']<=cap[0]['cap_m'] and any(a['tick']==cap[0]['tick'] and
                a['reserve_m']==.00015 and .0002<=a['commanded_m']<=cap[0]['limited_m'] and
                a['commanded_m']<=a['native_budget_m']-a['reserve_m']+1e-12 for a in sweeps)),
        'unchanged_shared_camera_budget': bool(len(cam)==2 and [x['action'] for x in cam]==['move','reuse']
            and cam[0]['attempts']+1==cam[1]['attempts']==r.get('attempts_camera')
            ==r['config']['budgets']['camera_adjust_attempts']),
        'unique_guarded_withdrawal': bool(target and len(ready)==1 and ready[0]['tick']==target['tick']
            and ready[0]['accepted'] and not ready[0]['ready_before'] and ready[0]['ready_after']
            and ready[0]['closed_after'] and last['tick']>target['tick']),
    }
    result = dict(passed=all(checks.values()),checks=checks,predictions_sha256=digest(seal),
                  terminal_structure=structure,final_m=last.get('cut_length_m'),actual_closed=r.get('actual_closed'),
                  actual_ready=r.get('actual_ready'),closures=[a['tick'] for a in cuts],
                  optical=reads,withdrawal=ready,camera=cam,real_10_mm_tested=False,disturbances_tested=False)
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
