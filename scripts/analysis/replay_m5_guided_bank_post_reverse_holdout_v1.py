"""Seal the stationary post-reverse v3 optical holdout, then score structure."""
import argparse
from pathlib import Path

import numpy as np

import replay_m5_guided_bank_holdout_v1 as replay
from replay_cell_v2 import DATA, ROOT, digest, load, material_state, write
from replay_m5_guided_reverse_v1 import events

SPEC = ROOT/'config/task/m5_guided_bank_post_reverse_holdout_v1.json'
DEV = DATA/'m5_guided_reverse_capture_v1'
SPOOL = 'm5_guided_bank_post_reverse_holdout_v1_'


def registration(folder):
    return dict(underlying=replay.registration(folder),
                scorer_sha256=digest(Path(__file__)),
                replay_sha256=digest(Path(replay.__file__)))


def predict(folder, frames):
    roundtrip = registration(folder)
    replay.predict(folder, frames)
    p = folder/'predictions.json'
    sealed = load(p)
    old = load(DEV/'predictions.json')['cases']
    immediate = {}
    for case,row in sealed['cases'].items():
        if not row['optics']:
            continue
        raw = folder/(case+'.json')
        if digest(raw)!=row['report_sha256']:
            raise ValueError('acquisition report changed after prediction')
        r = load(raw)
        anchor, = events(r,'post_reverse_holdout_acquired')
        f = frames/(SPOOL+case)/anchor['immediate_file']
        if f.name!=anchor['immediate_file'] or digest(f)!=anchor['immediate_sha256']:
            raise ValueError('unsealed immediate exposure')
        with np.load(f,allow_pickle=False) as a:
            identity = replay.rgbd_id(a['rgb'],a['depth'])
            camera = {k:a[k] for k in ('cam_R','cam_t','hfov_rad','focal','far')}
        cap, = events(r,'diagnostic_final_capture')
        last = frames/(SPOOL+case)/cap['file']
        if digest(last)!=row['optics']['after']['sha256']:
            raise ValueError('held exposure drift')
        with np.load(last,allow_pickle=False) as a:
            same_camera = all(np.array_equal(v,a[k]) for k,v in camera.items())
        old_b,old_a = (sealed['development_rgbd_ids'][old[case]['optics'][k]['sha256']]
                       for k in ('before','after'))
        immediate[case] = dict(sha256=anchor['immediate_sha256'],rgbd_id=identity,
                               matched_before=row['optics']['before']['rgbd_id']==old_b,
                               matched_immediate_after=identity==old_a,matched_camera=same_camera)
    write(folder/'immediate_optics.json',dict(registration=roundtrip,
                                             predictions_sha256=digest(p),cases=immediate))


def score(folder):
    p = folder/'predictions.json'
    q = folder/'immediate_optics.json'
    pred, anchors = load(p),load(q)
    reg = registration(folder)
    plan = load(SPEC)
    if (anchors['registration']!=reg or anchors['predictions_sha256']!=digest(p)
            or pred['registration']!=reg['underlying'] or set(pred['cases'])!=set(plan['cases'])
            or set(anchors['cases'])!={k for k,v in pred['cases'].items() if v['optics']}):
        raise ValueError('unsealed post-reverse holdout predictions')
    prior_ids = {load(DEV/(c+'.json'))['run_id'] for c in plan['cases']}
    late_ids = [v['optics']['after']['rgbd_id'] for v in pred['cases'].values() if v['optics']]
    rows = []
    for case,cap in plan['cases'].items():
        src = pred['cases'][case]
        row = dict(case=case,captured=False,qualified=False,reason='missing run')
        rows.append(row)
        if src['report_sha256'] is None:
            continue
        raw = folder/(case+'.json')
        if digest(raw)!=src['report_sha256']:
            raise ValueError('acquisition report changed')
        r = load(raw)
        time = events(r,'post_reverse_closed_dwell')
        cuts = events(r,'closure')
        obs = r['observations']
        issued = events(r,'diagnostic_final_advance_request')
        grabs = events(r,'diagnostic_final_capture')
        waypoints = events(r,'reverse_waypoint_recorded')
        segments = events(r,'closed_reverse_segment')
        unique_run = r['run_id'] not in prior_ids
        prior_ids.add(r['run_id'])
        row.update(reason=r['error'] or r.get('reason'),captured=bool(grabs),dwell=time,
                   closures=[e['tick'] for e in cuts],closed=r.get('actual_closed'),
                   ready=r.get('actual_ready'))
        if not grabs:
            continue
        e, = grabs
        anchor, = events(r,'post_reverse_holdout_acquired')
        early = anchors['cases'][case]
        if early['sha256']!=anchor['immediate_sha256']:
            raise ValueError('immediate sensor does not join report')
        f1,f2 = folder/(case+'_structure.npz'),folder/(case+'_immediate_structure.npz')
        if (f1.name!=e['structure_file'] or digest(f1)!=e['structure_sha256']
                or f2.name!=anchor['immediate_structure_file']
                or digest(f2)!=anchor['immediate_structure_sha256']):
            raise ValueError('unsealed structural samples')
        with np.load(f1,allow_pickle=False) as a, np.load(f2,allow_pickle=False) as b:
            before,mid,after = a['before_edges'],b['edges'],a['after_edges']
            stable = np.array_equal(before,mid) and np.array_equal(mid,after)
            state = material_state(after)
        mm = state['prefix_rows']
        expected = 8 if case=='short' else 9
        reviews = [v for v in events(r,'guided_prefix_review') if v['tick']>cuts[-1]['tick']] if cuts else []
        mechanics = bool(unique_run and not r['error'] and not r['cleanup_error']
                         and r['actual_closed'] and not r['actual_ready'] and r['final_state']=='FAILED'
                         and stable and mm==expected and state['farthest_row_end']<=10 and obs
                         and abs(obs[-1]['cut_length_m']-mm*.001)<=1e-12
                         and all(not a['faults'] and not a['torn'] and a['cut_length_m']<=.010+1e-12 for a in obs)
                         and len(cuts)==3 and all(a['direct_front'] and a['scissors_valid'] for a in cuts)
                         and len(issued)==1 and issued[0]['fixed_cap_m']==cap
                         and 1<=len(segments)<=4 and len(waypoints)==len(segments)+1
                         and all(a['accepted'] and np.allclose(a['q'],b['q'],atol=1e-6,rtol=0)
                                 for a,b in zip(segments,reversed(waypoints[:-1]),strict=True))
                         and len(reviews)==3 and all(v['physically_closed'] for v in reviews)
                         and [a['steps'] for a in time]==plan['hold_batches_steps']
                         and all(a['accepted'] and a['time_after']>a['time_before'] for a in time)
                         and segments[-1]['tick']<anchor['immediate_tick']==reviews[1]['tick']
                         <time[0]['tick']<time[-1]['tick']==e['tick']==anchor['tick']==reviews[-1]['tick'])
        pair = src['optics']
        if pair['before']['sha256']!=e['pre_sha256'] or pair['after']['sha256']!=e['sha256']:
            raise ValueError('unmatched optical and structure')
        late = pair['after']['rgbd_id']
        distinct = not pair['after']['development_duplicate'] and late_ids.count(late)==1
        optical = {k:[dict(sigma=v['sigma'],verdict=v['verdict'],prefix_mm=v['prefix_mm'],reason=v['reason'])
                      for v in s['variants']] for k,s in pair.items()}
        goal = 'BELOW' if expected==8 else 'TARGET'
        correct = all(len(optical[k])==2 and {v['sigma'] for v in optical[k]}=={0.,.0005}
                      and all((v['verdict'],v['prefix_mm'])==want for v in optical[k])
                      for k,want in (('before',('UNKNOWN',None)),('after',(goal,expected))))
        matched = all(early[k] for k in ('matched_before','matched_immediate_after','matched_camera'))
        row.update(qualified=mechanics and matched and distinct and correct,mechanics_verified=mechanics,
                   prior_optics_matched=matched,distinct_rgbd=distinct,actual_mm=mm,structure_unchanged=bool(stable),
                   farthest_row_end_mm=state['farthest_row_end'],optics=optical)
    result = dict(predictions_sha256=digest(p),immediate_optics_sha256=digest(q),
                  passed=all(v['qualified'] for v in rows),tested_10_mm=False,
                  nominal_closed_loop_tested=False,authorizes_motion=False,rows=rows)
    write(folder/'decision.json',result)
    print(result,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score'))
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--frames',type=Path)
    a = p.parse_args()
    replay.SPEC,replay.PREFIX = SPEC,SPOOL
    if a.stage=='predict':
        if a.frames is None:
            p.error('--frames required')
        predict(a.folder,a.frames)
    else:
        score(a.folder)


if __name__=='__main__':
    main()
