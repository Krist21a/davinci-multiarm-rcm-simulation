"""Seal frozen v3 readings before joining the new holdout's structural labels."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from replay_cell_v2 import DATA, ROOT, depths, digest, load, material_state, write
from replay_m5_guided_reverse_v1 import events
from m5_guided_bank_corridor_v3 import measure

SPEC = ROOT/'config/task/m5_guided_bank_holdout_v1.json'
V3 = DATA/'m5_guided_bank_corridor_v3/registration.json'
DEV = DATA/'m5_guided_reverse_capture_v1'
PREFIX = 'm5_guided_bank_holdout_v1_'


def registration(folder):
    plan = load(SPEC)
    lock = folder/'acquisition_lock.json'
    acquire = folder/'registration.json'
    a, r = load(lock),load(acquire)
    if a['protocol']!=plan or a['policy']!=plan['id'] or r['policy']!=plan['id']:
        raise ValueError('holdout policy changed')
    files = (plan['pins'] | load(V3)['sources'] | a['sources'] | r['sources'])
    if any(digest(ROOT/k)!=v for k,v in files.items()):
        raise ValueError('holdout source or frozen-reader pin changed')
    scoring = (Path(__file__).resolve(),Path(__file__).with_name('replay_cell_v2.py'),
               Path(__file__).with_name('cell_v2_controls.py'),
               Path(__file__).with_name('replay_m5_guided_reverse_v1.py'),
               ROOT/'scripts/task/seam_topology.py')
    return dict(acquisition_lock_sha256=digest(lock),registration_sha256=digest(acquire),
                sources={p.relative_to(ROOT).as_posix():digest(p) for p in scoring})


def rgbd_id(rgb,z):
    h = hashlib.sha256()
    for arr in (rgb,z):
        h.update(repr((arr.shape,arr.dtype.str)).encode('ascii'))
        h.update(np.ascontiguousarray(arr))
    return h.hexdigest()


def development_ids(frames):
    old = load(V3)['images']
    exposures = {}
    for key,sha in old.items():
        parts = key.split('/')
        if parts[0]=='guided':
            p = frames/'m5_guided_entry_clearance_v1_nominal'/parts[-1]
        elif parts[0]=='reverse':
            p = frames/('m5_guided_reverse_capture_v1_'+parts[1])/parts[-1]
        else:
            p = DATA/key
        if digest(p)!=sha:
            raise ValueError('development archive changed')
        if sha not in exposures:
            with np.load(p,allow_pickle=False) as f:
                exposures[sha] = rgbd_id(f['rgb'],f['depth'])
    return exposures


def predict(folder,frames):
    reg = registration(folder)
    development = development_ids(frames)
    cases = {}
    for case in load(SPEC)['cases']:
        file = folder/(case+'.json')
        row = dict(report_sha256=digest(file) if file.is_file() else None,optics={})
        cases[case] = row
        if not file.is_file():
            continue
        r = load(file)
        if r['registration_sha256']!=reg['registration_sha256'] or r['case']!=case:
            raise ValueError('unregistered acquisition')
        captures = events(r,'diagnostic_final_capture')
        if not captures:
            continue
        e, = captures
        pose = None
        for label,key,sha_key in (('before','pre_file','pre_sha256'),('after','file','sha256')):
            frame = frames/(PREFIX+case)/e[key]
            if frame.name!=e[key] or digest(frame)!=e[sha_key]:
                raise ValueError('optical exposure pin changed')
            with np.load(frame,allow_pickle=False) as f:
                rgb,z = f['rgb'],f['depth']
                angle,far = f['hfov_rad'].item(),f['far'].item()
                if rgb.dtype!=np.uint8 or rgb.shape!=(1920,2560,3) or z.shape!=rgb.shape[:2] or abs(
                        angle-np.deg2rad(20))>1e-6:
                    raise ValueError('unregistered camera optics')
                current = [f[k] for k in ('cam_R','cam_t','hfov_rad','focal','far')]
                if pose is not None and not all(np.array_equal(a,b) for a,b in zip(pose,current,strict=True)):
                    raise ValueError('camera differs across reverse path')
                pose = current
                identity = rgbd_id(rgb,z)
                variants = [dict(sigma=s,**measure(rgb,d,far=far,sigma=s)) for s,d in depths(z)]
            row['optics'][label] = dict(sha256=e[sha_key],rgbd_id=identity,
                                       development_duplicate=identity in development.values(),variants=variants)
    write(folder/'predictions.json',dict(registration=reg,development_rgbd_ids=development,cases=cases))


def score(folder):
    path = folder/'predictions.json'
    p = load(path)
    plan = load(SPEC)
    if p['registration']!=registration(folder) or set(p['cases'])!=set(plan['cases']):
        raise ValueError('unsealed holdout prediction')
    cleared_ids = [r['optics']['after']['rgbd_id'] for r in p['cases'].values() if r['optics']]
    run_ids = {load(DEV/(c+'.json'))['run_id'] for c in plan['cases']}
    result = []
    for case,cap in plan['cases'].items():
        src = p['cases'][case]
        row = dict(case=case,captured=False,qualified=False,reason='not run')
        result.append(row)
        if src['report_sha256'] is None:
            continue
        raw = folder/(case+'.json')
        if digest(raw)!=src['report_sha256']:
            raise ValueError('run changed after optical sealing')
        run = load(raw)
        distinct_run = run['run_id'] not in run_ids
        run_ids.add(run['run_id'])
        dwell = events(run,'holdout_closed_dwell')
        cuts = events(run,'closure')
        captures = events(run,'diagnostic_final_capture')
        obs = run['observations']
        row.update(reason=run['error'] or run.get('reason'),captured=bool(captures),
                   mechanically_measured_last_mm=obs[-1]['cut_length_m']*1000 if obs else None,
                   closures=[e['tick'] for e in cuts],dwell=dwell,closed=run.get('actual_closed'),
                   ready=run.get('actual_ready'))
        if not captures:
            continue
        e, = captures
        arms = events(run,'diagnostic_final_bite_armed')
        moves = events(run,'diagnostic_final_advance_request')
        waypoints = events(run,'reverse_waypoint_recorded')
        reverse = events(run,'closed_reverse_segment')
        filename = case+'_structure.npz'
        if filename!=e['structure_file'] or digest(folder/filename)!=e['structure_sha256']:
            raise ValueError('unsealed structure')
        with np.load(folder/filename,allow_pickle=False) as a:
            before,after = a['before_edges'],a['after_edges']
        same = np.array_equal(before,after)
        state = material_state(after)
        n = state['prefix_rows']
        expected = 8 if case=='short' else 9
        mechanics = bool(not run['error'] and not run['cleanup_error'] and distinct_run
                         and run['final_state']=='FAILED' and run['actual_closed'] and not run['actual_ready']
                         and obs and obs[0]['cut_length_m']==0. and n==expected and same
                         and abs(obs[-1]['cut_length_m']-n*.001)<=1e-12 and state['farthest_row_end']<=10
                         and all(not a['faults'] and not a['torn'] and a['cut_length_m']<=.010+1e-12 for a in obs)
                         and len(cuts)==3 and all(a['direct_front'] and a['scissors_valid'] for a in cuts)
                         and len(arms)==len(moves)==1 and arms[0]['matched'] and moves[0]['fixed_cap_m']==cap
                         and [a['steps'] for a in dwell]==plan['hold_batches_steps']
                         and all(a['accepted'] and a['time_after']>a['time_before'] for a in dwell)
                         and arms[0]['tick']<dwell[0]['tick']<dwell[-1]['tick']<moves[0]['tick']<cuts[-1]['tick']
                         and 1<=len(reverse)<=4 and len(waypoints)==len(reverse)+1
                         and all(a['accepted'] and np.allclose(a['q'],b['q'],atol=1e-6,rtol=0)
                                 for a,b in zip(reverse,reversed(waypoints[:-1]),strict=True)))
        pair = src['optics']
        if pair['before']['sha256']!=e['pre_sha256'] or pair['after']['sha256']!=e['sha256']:
            raise ValueError('optical/structure pairing changed')
        distinct = (not pair['after']['development_duplicate']
                    and cleared_ids.count(pair['after']['rgbd_id'])==1
                    and pair['after']['rgbd_id']!=pair['before']['rgbd_id'])
        observed = {k:[dict(sigma=v['sigma'],verdict=v['verdict'],prefix_mm=v['prefix_mm'],
                            reason=v['reason']) for v in q['variants']] for k,q in pair.items()}
        target = 'BELOW' if expected==8 else 'TARGET'
        correct = all((v['verdict'],v['prefix_mm'])==wanted for k,wanted in (
            ('before',('UNKNOWN',None)),('after',(target,expected))) for v in observed[k])
        row.update(actual_mm=n,farthest_row_end_mm=state['farthest_row_end'],structure_unchanged=bool(same),
                   mechanics_verified=mechanics,distinct_rgbd=distinct,optics=observed,
                   qualified=mechanics and distinct and correct)
    passed = all(r['qualified'] for r in result)
    decision = dict(predictions_sha256=digest(path),passed=passed,matched_temporal_holdout=passed,
                    tested_10_mm=False,nominal_closed_loop_tested=False,authorizes_motion=False,rows=result)
    write(folder/'decision.json',decision)
    print(decision,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score'))
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--frames',type=Path)
    a = p.parse_args()
    if a.stage=='predict':
        if a.frames is None:
            p.error('--frames required')
        predict(a.folder,a.frames)
    else:
        score(a.folder)


if __name__=='__main__':
    main()
