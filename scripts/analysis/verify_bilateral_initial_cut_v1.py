"""Replay the two holding intervals, the intervening support and all cutter endpoints."""
import argparse
from copy import deepcopy
import csv
from pathlib import Path

import numpy as np

import verify_bilateral_initial_v1 as initial
from verify_bilateral_initial_v1 import (ARMS, START, audit, grid, mp, old, original, prior, read,
                                         require, screen, sha, stops)
import run_bilateral_initial_cut_v1 as run


def check_offset(d,batch):
    grip = d['grip']
    depth = grip['arms']['psm1']['depth_mm']
    scale = max(0.,min(1.,11.-20000*grip['layer_m']))
    fraction = max(0.,min(1.,5.*depth-17.))
    selected = batch['selected_mm']
    delta = (1.-fraction)*scale*selected['thin']+fraction*selected['deep']
    require(abs(delta-d['placement']['offset_mm'])<1e-9, 'wrong interpolation')


def check_fourth(points,v,limit,item):
    first,before,after,actual = points
    residual = after-first
    forecast = float(np.linalg.norm(6*after-5*before-first)*1000)
    returning = bool(forecast >= .05 and residual@residual < (before-first)@(before-first)
                     and residual@(before-after)>0.)
    require(item.get('returning',False) is returning, 'incorrect fourth opening classification')
    if not returning:
        return mp.check_endpoint(points,v,limit,item)
    require(np.linalg.norm(residual)<.00005 and abs(item['forecast_mm']-forecast)<1e-8
            and not item['refreshed'] and np.allclose(item['target_m'],first,atol=1e-11,rtol=0),
            'unverified retention of original aim')
    tip = np.asarray(item['tip_m'])
    dist = float(np.linalg.norm(actual-first)*1000)
    tip_error = float(np.linalg.norm(actual-tip)*1000)
    require(tip.shape==(3,) and max(dist,tip_error)<.05 and np.linalg.norm(tip-first)<.00005
            and abs(item['original_drift_mm']-dist)<1e-8 and abs(item['residual_mm']-dist)<1e-8
            and abs(item['tip_error_mm']-tip_error)<1e-8, 'unchecked fourth closure')
    return first


def rejected_unmodified(points, item):
    """Audit a small forecast followed by actual overshoot. Never accept a closure here."""
    first, before, after, final = points
    forecast = float(np.linalg.norm(6*after-5*before-first)*1000)
    tip = np.asarray(item['tip_m'])
    residual = float(np.linalg.norm(final-first)*1000)
    measured = float(np.linalg.norm(final-tip)*1000)
    require(not item['refreshed'] and 'returning' not in item and forecast < .05
            and np.linalg.norm(after-first) < .00005 and abs(forecast-item['forecast_mm']) < 1e-8
            and np.allclose(item['target_m'], first, rtol=0, atol=1e-11), 'unexpected aim before stop')
    require(tip.shape == (3,) and residual >= .05 and abs(item['original_drift_mm']-residual) < 1e-8
            and abs(item['residual_mm']-residual) < 1e-8 and abs(item['tip_error_mm']-measured) < 1e-8,
            'unverified target overshoot')
    return first


def check_aim(d,nodes,v, *, rejected=False):
    frames = [f['phase'] for f in d['tracking']]
    active = [i for i,f in enumerate(d['monitor']) if f['stage']=='active']
    records = d['multipoint']['aims']
    require(len(records)==4 and len(d['tissue']['cut_events'])==4-int(rejected)
            and len(active)==len(frames), 'aim count')
    fk = run.base.CutterFK(**{k:np.asarray(x) if isinstance(x,list) else x
                             for k,x in read(run.base.FK)['calibration'].items()})
    for j,row in enumerate((3,5,7,9)):
        a,b = (active[frames.index(phase+'_'+str(row))]-1 for phase in ('align','advance'))
        stopped = rejected and row==9
        c = len(nodes)-1 if stopped else active[frames.index('cut_'+str(row))]-1
        item = records[j]
        require(b-a==(33 if j==0 else 18) and c-b==15
                and (item['row'],item['opening_frame'],item['closure_frame'])==(row,b,c)
                and (row==9 or 'returning' not in item), 'endpoint timing')
        sample = nodes[[a,b-3,b,c]]
        points = (sample[:,row-1,11]+sample[:,row,12])/2-.0001*v
        limit = d['protocol']['max_advance_mm'][j]
        if stopped:
            target = rejected_unmodified(points,item)
        else:
            target = (check_fourth if row==9 else mp.check_endpoint)(points,v,limit,item)
        begin,end = d['moves'][1+4*j:3+4*j]
        start,tip = (fk.pose(m['q'])[:,3] for m in (begin,end))
        require(begin['closed'] and not end['closed'] and np.linalg.norm(start-(points[0]-.001*limit*v))<=1e-6
                and np.linalg.norm(tip-target)<=1e-6 and np.linalg.norm(tip-item['tip_m'])<=1e-5, 'cutter FK')
    return records


def compare_opening(folder,previous,archive,nodes,tcp,opening):
    path = archive/folder.name/'support.npz'
    require(sha(path)==previous['support_sha256'] and previous['stop']['opening_frame']==opening,
            'incorrect fourth opening reference')
    with np.load(path,allow_pickle=False) as z:
        for key,values in [('nodes',nodes),('tcp',tcp)]:
            require(np.array_equal(z[key][:opening+1],values[:opening+1]),'unmatched fourth opening')
    return opening+1


def support_during_pause(folder,d,nodes,tcp,samples):
    e = d['events'][0]
    arm = next(a for a in ARMS if a!=e['arm'])
    j = list(ARMS).index(arm)
    start,end = e['start'],e['reclosed']
    local,heights = [],[]
    for k in range(start,end):
        cs = d['monitor'][k]['contacts'][arm]
        ids = [c['node'] for c in cs]
        require(len(set(ids))==len(ids)>=3,'missing support on intact arm')
        pose = tcp[k,j]
        xyz = nodes[k].reshape(-1,3)[ids]
        local.extend((xyz-pose[:,3])@pose[:,:3])
        heights.extend((c['upper'],c['lower']) for c in cs)
    pts = np.asarray(local)
    with np.load(folder/(arm+'_closed.npz'),allow_pickle=False) as z:
        pose = z['tcp']
        upper,lower = [mp.projected_surface((z[key]-pose[:,3])@pose[:,:3],z[key+'_faces'],pts,sign)
                       for key,sign in zip(mp.run.grip.FACES,(1,-1))]
    distances = np.concatenate((upper-pts[:,1],pts[:,1]-lower))
    require(np.allclose(np.column_stack((upper,lower)),heights,rtol=0,atol=1e-8)
            and np.all((distances>0)&(distances<d['grip']['layer_m']/2)), 'unsupported pause contacts')
    return dict(arm=arm,frames=end-start,min_deep=min(len(x[arm]) for x in samples[start:end]),
                verified_contacts=len(local))


def check_reentry(folder,d,batch,nodes,u,v,trace):
    expected = deepcopy(d['effective_grip'])
    if d['events'] and d['events'][0]['arm']=='psm1':
        expected['arms']['psm1']['shift_mm'] = 1.4
    return audit.check_reentry(folder,dict(d,effective_grip=expected),nodes,u,v,trace,batch['prior']['extension'])


def second_depth(folder, d, nodes, u, v, pre, hold):
    """Descriptive worst depth of the second deepest opposed node, including closure."""
    with np.load(folder/'psm1_closed.npz', allow_pickle=False) as z:
        closed = z['nodes'].reshape(14, 24, 3)
    stages = d['monitor']
    for window, start, end in ((pre, -1, START), (hold, hold['start_frame'], len(stages))):
        for arm, sign in ARMS.items():
            depths = []
            for k in range(start, end):
                frame = d['checkpoints']['closed'] if k == -1 else stages[k]
                xyz = closed if k == -1 else nodes[k]
                ids = [c['node'] for c in frame['contacts'][arm]]
                require(len(set(ids)) == len(ids) >= 3, 'missing distinct contacts in hold')
                points = xyz.reshape(-1, 3)[ids]
                edge = xyz[:, 0 if sign == 1 else -1]
                values = prior.parent.audit.edge_depths(edge, points, sign*u, v)
                depths.append(float(np.partition(values, -2)[-2]))
            item = window[arm]
            require(len(depths) == window['frames'] and np.isfinite(depths).all()
                    and sum(x < 2.5 for x in depths) == item['below_two_steps'], 'inconsistent second depth')
            item.update(min_second_depth_mm=min(depths), min_second_index=depths.index(min(depths)))


def score(folder,batch,pin,reference,archive):
    d = initial.registration(folder,batch,pin)
    check_offset(d,batch)
    name = folder.name
    prev = reference.get(name)
    group = ('control' if name in batch['prior']['study']['controls'] else 'holdout' if not prev
             else 'history' if prev['group']=='holdout' else 'development')
    nodes,tcp,u,v = initial.entry(folder,d)
    prefix = old.prefix(folder,d,nodes,tcp)
    if prev and d['placement']['offset_mm']==0.:
        require(prefix==prev['prefix'],'different preparation with unchanged inputs')
    grip = d['grip']
    r = dict(name=name,group=group,fault=d['slot']['fault'],layer_mm=1000*grip['layer_m'],
             friction=grip['friction'],depth_mm=grip['arms']['psm1']['depth_mm'],
             offset_v_mm=d['slot'].get('offset_v_mm'),placement_mm=d['placement']['offset_mm'],
             psm1_shift_mm=grip['arms']['psm1']['shift_mm'],psm3_shift_mm=grip['arms']['psm3']['shift_mm'],
             outcome=d['outcome'],phase=d['phase'],rejection=d.get('error'),completed=d['passed'],
             prefix=prefix,support_sha256=d['support_sha256'],centre_sha256=d['centre_sha256'],
             result_sha256=sha(folder/'result.json'),protocol_sha256=sha(folder/'protocol.json'),
             previous_released=prev['released'] if prev else None,
             previous_both=bool(prev['continuous_pass'] and not any(prev['pre_below_two'].values())) if prev else None,
             replicated=bool(prev and prev['support_sha256']==d['support_sha256']),
             closures=len(d['tissue']['cut_events']),initial_grip=False,physical_recovery=None,
             primary=None,signal_hit=False,released=False,pre_pass=False,continuous_pass=False,both_pass=False)
    r['setup'] = original.verify_setup(folder,d,nodes,tcp,u,v)
    effective = dict(d,grip=d['effective_grip'])
    loaded,r['initial'] = grid.initial_support(folder,effective)
    if not loaded:
        old.preload_stop(folder,effective,r,nodes,tcp,u,v)
        return r
    require(r['setup']['accepted'] and prefix['steps']==START
            and np.allclose(u,d['inward'],rtol=0,atol=1e-12),'unverified setup')
    r['initial_grip'] = True
    pre = initial.initial_window(folder,d,nodes,tcp,u,v,START)
    r.update(pre=pre,pre_pass=all(pre[a]['min_deep']>=2 for a in ARMS))
    with np.load(folder/'centre.npz',allow_pickle=False) as z:
        centre,rest = z['centre'],z['rest']
    signals = mp.alarm_flags(d)
    trace = old.depth_trace(d,nodes,u,v)
    active_grip = check_reentry(folder,d,batch,nodes,u,v,trace)
    current = dict(d,grip=active_grip)
    challenge = grid.check_challenge(current,nodes,tcp,v)
    samples = audit.deep_samples(d,nodes,tcp,u,v)
    if d['slot']['fault']=='nominal':
        require(not signals and not d['events'] and not challenge and d['passed'],'false alarm')
    else:
        require(challenge and len(signals)==1 and signals[0]['frame']==START
                and signals[0]['arm']==challenge['arm'],'incorrect alarm')
        expected = d['recovery']['scenarios'][name]['expected']
        restored = stops.physical_pause(folder,current,challenge,nodes,tcp,rest,u,v)
        require(restored,'incomplete physical pause')
        r.update(primary=challenge['alarm'],physical_recovery=restored,signal_hit=signals[0]['signals'][expected],
                 pause_support=support_during_pause(folder,d,nodes,tcp,samples))
        if challenge['detected']:
            require(grid.recovery(folder,current,challenge,nodes,tcp,rest,u,v)==restored,'recovery mismatch')
    hold = mp.hold_window(folder,d,nodes,tcp,u,v)
    second_depth(folder, d, nodes, u, v, pre, hold)
    start = hold['start_frame']
    for a in ARMS:
        require(hold[a]['min_deep']==min(len(x[a]) for x in samples[start:]),'wrong deep count')
        hold[a]['second_margin_mm'] = audit.second_margin(samples[start:],a)
    r.update(hold=hold,alarms=signals,plan=d['multipoint'].get('plan'),contact_depths=trace)
    if d['phase']!='complete':
        check_stop(folder,current,nodes,tcp,u,v,centre,rest,samples,r)
        return r
    require(d['passed']==bool(not challenge or challenge['detected'] and r['signal_hit']),'primary score mismatch')
    if not d['passed']:
        require(d['error']==('incorrect alarm or incomplete recovery' if r['signal_hit']
                             else 'missed expected signal'),'unexplained rejection')
    r['history'] = prior.replay(current,nodes,tcp,u,v,centre)
    r['mechanics'] = prior.damage(folder,current)
    r['aim'] = check_aim(d,nodes,v)
    if name=='new_a_minus':
        r['matched_opening_frames'] = compare_opening(folder,prev,archive,nodes,tcp,r['aim'][-1]['opening_frame'])
    r['feedback'] = audit.feedback(current,centre,rest,u,samples)
    post = (not challenge or r['signal_hit']) and all(hold[a]['min_deep']>=2 for a in ARMS)
    r.update(released=True,continuous_pass=post,both_pass=post and r['pre_pass'])
    return r


def check_stop(folder,d,nodes,tcp,u,v,centre,rest,samples,r):
    require(not d['passed'] and (d['phase'],d['error']) in [('align_9','stale before advance'),
            ('advance_9','stale target at closure')] and r['closures']==3, 'unexplained stop in '+folder.name)
    r['history'] = screen.prefix_support(d,nodes,tcp,u,v,centre)
    stops.feedback_prefix(d,centre,rest,u)
    require(len(d['decisions'])==15,'feedback count before stop')
    active = [i for i,f in enumerate(d['monitor']) if f['stage']=='active']
    for item in d['decisions']:
        k = item['step']-1
        f = d['tracking'][k]
        _,capped = audit.rate(d,item,samples[active[k]],k>=START,f['pull_mm'],f['strain'])
        require(not capped,'unexpected capped feedback')
    if d['phase']=='advance_9' and not d['multipoint']['aims'][-1]['refreshed']:
        r['stop'] = unmodified_stop(folder,d,nodes,v)
    else:
        r['stop'] = screen.stop_damage(folder,d,nodes,v)
    r['aim'] = d['multipoint']['aims']


def unmodified_stop(folder, d, nodes, v):
    moves, stats = d['moves'], d['tissue']
    events = stats['cut_events']
    require(len(moves)==15 and all(m['accepted'] for m in moves) and not moves[-1]['closed']
            and len(d['room_mm'])==3 and min(d['room_mm'])>0
            and 'ready' not in d['checkpoints'] and 'continuous_ids' not in d
            and not any(s.startswith('release') for s in d['checkpoints']), 'action after stop')
    baseline = prior.parent.DamageBaseline(read(folder/'uncut.json'))
    for row in (3,5,7):
        prior.parent.check_table(baseline,read(folder/f'edges_{row}.json'),row)
    require(not (folder/'edges_9.json').exists() and read(folder/'final.json')==read(folder/'edges_7.json')
            and len(events)==3 and sum(e['constraints'] for e in events)==stats['cut']
            and stats['cut']+stats['seam_releases']==14 and not stats['torn']
            and all(e['arm']=='psm2' and e['constraints']>0 and abs(e['from_angle']-.5)<1e-6
                    and abs(e['to_angle'])<1e-6 for e in events), 'damage at refused fourth closure')
    last = check_aim(d,nodes,v,rejected=True)[-1]
    b = last['opening_frame']
    points = (nodes[:,8,11]+nodes[:,9,12])/2-.0001*v
    before, after = np.linalg.norm(points[[b-3,b]]-points[b-18],axis=1)*1000
    return dict(row=9,opening_frame=b,before_open_mm=float(before),after_open_mm=float(after),
                original_drift_mm=last['original_drift_mm'],residual_mm=last['residual_mm'],
                tip_error_mm=last['tip_error_mm'])


def tally(rows):
    for r in rows:
        require(r['pre_pass']==bool(r['initial_grip'] and r['pre']['frames']==START+1 and
                all(r['pre'][a]['min_deep']>=2 for a in ARMS)), 'initial hold overclaim')
        require(r['continuous_pass']==bool(r['released'] and r['physical_recovery'] and r['signal_hit']
                and r['closures']==4 and all(r['hold'][a]['min_deep']>=2 for a in ARMS)), 'post hold overclaim')
        require(r['both_pass']==(r['continuous_pass'] and r['pre_pass'])
                and (not r['completed'] or r['primary']=='slip' and r['released']), 'completion overclaim')
    counts = {k:sum(bool(r[k]) for r in rows) for k in ('initial_grip','pre_pass','physical_recovery',
              'signal_hit','completed','released','continuous_pass','both_pass')}
    counts.update(scheduled=len(rows),closures=sum(r['closures'] for r in rows),
                  strict_both=sum(r['completed'] and r['both_pass'] for r in rows),
                  pause_two=sum(r.get('pause_support',{}).get('min_deep',0)>=2 for r in rows),
                  retained_aim=sum(any(x.get('returning') for x in r.get('aim',[])) for r in rows))
    return counts


def summarize(rows,batch):
    require(len(rows)==len(batch['cases']) and {r['name'] for r in rows}==set(batch['cases']), 'incomplete grid')
    groups = {k:[r for r in rows if r['group']==k] for k in ('control','development','history','holdout')}
    require([len(v) for v in groups.values()]==[4,16,4,4], 'incorrect denominators')
    copies = sum(r['completed'] and r['replicated'] and r['released'] for r in groups.pop('control'))
    pairs = {}
    for group,items in groups.items():
        for r in items:
            key,direction = r['name'].rsplit('_',1)
            pair = pairs.setdefault(key,{})
            require(direction in ('plus','minus') and direction not in pair, 'invalid direction')
            pair[direction] = r
    require(len(pairs)==12 and all(len(pair)==2 for pair in pairs.values()), 'missing signed pairs')
    for pair in pairs.values():
        a,b = pair['plus'],pair['minus']
        require(a['group']==b['group'] and a['offset_v_mm']==-b['offset_v_mm']>0 and a['prefix']==b['prefix']
                and all(a[k]==b[k] for k in ('layer_mm','depth_mm','friction','placement_mm')), 'different pair')
    results = {key:tally(values) for key,values in groups.items()}
    previous = sum(r['previous_both'] for r in groups['development'])
    require(previous==4, 'wrong development baseline')
    lost = [r['name'] for r in groups['development']+groups['history'] if r['previous_released'] and not r['released']]
    progress = copies==4 and not lost and results['development']['both_pass']>previous
    targets = {key:copies==4 and item['both_pass']==item['scheduled'] for key,item in results.items()}
    return dict(controls_reproduced=copies,matched_pairs=len(pairs),previous_development_both=previous,
                lost_releases=lost,progress=progress,targets=targets,**results)


def verify(root,archive):
    batch = run.manifest()
    reference,pin = initial.sources(root,batch)
    for name,source in [('pilot',initial.run),('reverse',initial.reverse)]:
        evidence = read(run.RESULTS/(name+'.json'))
        require(evidence['verifier_sha256']==sha(Path(initial.__file__))
                and initial.select(evidence['cases'],source.manifest())==evidence['selected_mm'],
                'pilot scores or verifier changed')
    rows = [score(root/name,batch,pin,reference,archive) for name in batch['cases']]
    return dict(id=batch['initial_study']['id'],stage=batch['stage'],batch_sha256=pin,
                pilot_verifier_sha256=sha(Path(initial.__file__)),verifier_sha256=sha(Path(__file__)),
                parent_sha256=sha(initial.run.REFERENCE),evidence_verified=True,
                selected_mm=batch['selected_mm'],**summarize(rows,batch),cases=rows)


def flat_row(r):
    row = {key:r[key] for key in ('name','group','layer_mm','friction','depth_mm','offset_v_mm',
           'placement_mm','psm1_shift_mm','psm3_shift_mm','outcome','phase','rejection','primary','signal_hit',
           'closures','released','previous_both','pre_pass','continuous_pass','both_pass','completed')}
    for arm in ARMS:
        row[arm+'_transport_mm'] = r['initial'].get(arm,{}).get('transport_mm')
        for window in ('pre','hold'):
            for key in ('min_contacts','min_deep','below_two_steps','first_below_two',
                        'min_second_depth_mm','second_margin_mm'):
                row[arm+'_'+window+'_'+key] = r.get(window,{}).get(arm,{}).get(key)
    row['pause_support_min_deep'] = r.get('pause_support',{}).get('min_deep')
    last = next((x for x in r.get('aim',[]) if x['row']==9),{})
    for key in ('forecast_mm','refreshed','returning','original_drift_mm','residual_mm','tip_error_mm'):
        row['fourth_'+key] = last.get(key,False if key=='returning' and last else None)
    row['stop_after_open_mm'] = r.get('stop',{}).get('after_open_mm')
    row['late_mae'] = r.get('feedback',{}).get('late_mae')
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--csv',type=Path)
    args = parser.parse_args()
    report = verify(args.root,args.archive)
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        run.base.write(args.out,report)
    if args.csv:
        entries = [flat_row(r) for r in report['cases']]
        args.csv.parent.mkdir(parents=True,exist_ok=True)
        with args.csv.open('x',encoding='utf-8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(entries[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(entries)
    print({k:v for k,v in report.items() if k!='cases'})
