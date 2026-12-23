"""Paired, non-actuating comparison of the existing V16 near observer at a rotated ECM."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_arrival as source
import phase4_field_placement as study
import phase4_field_wall as native
from phase4_field_arrival import (ROOT,HOME,DATA,trial,sha,check,read,emit,lock,verified_file,SLOTS,
    TAGS,KEYS,support,s,task,view,camera,child,crop,FIELD)
from phase4_field_placement import wall,placement

ID = 'phase4_field_placement_v1'
OUT = DATA/ID
METHODS = ('original','window','center','native')


def plan(pin):
    original = read(source.OUT/'start.json')
    check(sha(source.OUT/'lock.json')==pin and read(source.OUT/'lock.json')==lock(source.OUT)
          and original==source.plan(original['source']),'unverified near observations')
    modules = (native,study,source,wall,wall.wall,wall.previous,wall.previous.rim,wall.window,placement,
               placement.fit,placement.previous,placement.previous.paired,placement.previous.paired.third,
               placement.visible,placement.visible.local,placement.visible.current,support,support.primary)
    files = [Path(__file__),*[Path(m.__file__) for m in modules]]
    return dict(id=ID,parent=pin,physical=original['physical'],authority=False,qualification=False,
        independent_trials=0,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Use the original full WORK near result as baseline. Compare V16 wall and fitted placement '
        'on the calibrated window, central crop and complete native exposure. '
        'Use the original camera for the intact datum and the measured station after rotation for the slit. '
        'Do not move or choose the better reader per episode. Independently test the last parked image in '
        'the same camera pose as a flow reference for the first near frame only if all original readings '
        'were missing. Retain the original span reference and all vetoes. No second-frame changes. Separately evaluate the reverse correspondence after '
        'both frames have arrived, only on a missing first measurement with an accepted second one. '
        'These are correlated readings. Fixed-occlusion optics were used for interface development.',
        assessment='After optical lock check support actions against the same rows, closed correction, '
        'direction, 2 mm advance and >0.30 mm terminal clearance against both recorded states. '
        'Credit joint evidence only if the physical approach, both near snapshots and both support readings '
        'are verified. No simulated or real third cut and no independent validation credit.')


def span(event):
    now = event['reply']['current']
    status = support.source.sensor.visibility.inspect(now)
    check(event['timing']==camera.assess(event['timing']['functional'],event['timing']['ms'])
          and (not event['timing']['functional'] or status['good']),'inconsistent support action')
    return dict(ids=event['ids'],measurement=now['measurement'],accepted=event['timing']['functional'],
                adjacent=event.get('adjacent',{}).get('ids'),timing=event['timing'])


def forecast(n,row,files,batch,constants,ask,reader,full):
    if not row['close']:
        return None
    folder = trial.OUT/n
    d = read(verified_file(trial.OUT,n,files,'run.json'))
    remote,near = row['remote'],row['close']
    parked = child(n,d,KEYS[-1],'window',3,files)
    w = {k:child(n,d,k,'window',i,files) for i,k in enumerate(TAGS,4)}
    raw = {k:child(n,d,k,'native',i,files) for i,k in enumerate(TAGS,4)}
    c = {k:wall.window.crop(raw[k]) for k in TAGS}
    ref = crop(folder,files,'arrival',d['observations']['arrival']['digest'])
    initial = d['approach']['hold'][TAGS[0]]
    old = near['events'][TAGS[0]]
    check(all(span(initial)[k]==old[k] for k in ('timing','measurement','ids')),
          'different baseline support')
    extra = study.prior(remote['items'][KEYS[-1]]['row'],near['rows'][TAGS[0]],parked,
                        w[TAGS[0]],initial,ask,ref)
    second = d['approach']['hold'][TAGS[1]]
    delayed = study.reverse(near['rows'],initial,second,w,ask,ref)
    outcomes = {}
    for mode,arrays,sensor in (('window',w,reader),('center',c,reader),('native',raw,full)):
        outcomes[mode] = study.candidate(sensor,arrays,near,remote,d['observations']['settled'],
            batch['station'],constants,batch['binding']['settings'])
    return dict(outcomes=outcomes,missing=support.missing(initial),prior=span(extra) if extra else None,
                primary=span(initial),second=span(second),reverse=span(delayed) if delayed else None)


def predict(pin):
    cfg = plan(pin)
    check(not OUT.exists() and not (FIELD/'scores.json').exists()
          and not (source.OUT/'scores.json').exists(),'predict first')
    files = read(trial.OUT/'lock.json')
    batch = read(trial.OUT/'registration.json')
    constants = trial.first.reach.constants()
    data = read(source.OUT/'predictions.json')['rows']
    with (patch.object(view,'trial',trial),s.live.instruments() as (ask,_),
          wall.channel(*trial.first.archive.constants()) as reader,
          native.channel(*trial.first.archive.constants()) as full):
        rows = {n:forecast(n,data[n],files,batch,constants,ask,reader,full) for n in SLOTS}
    check(plan(pin)==cfg and not (FIELD/'scores.json').exists(),'source changed')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',dict(rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def test_path(plan,q,model,nodes,u,v):
    if plan is None:
        return None
    start,end = [np.asarray(plan['candidates'][-1][k]) for k in ('start_q','hypothetical_q')]
    check(plan['prefix']==5 and plan['goal_q']==start.tolist(),'different planned stroke')
    a,b = model.pose(start),model.pose(end)
    points = nodes[5,11:13].mean(0)
    gap = min(task.path.clearance(model,model.pose(j),points,v) for j in np.linspace(q,start,16))
    travel = task.path.distance(a[:,3],b[:,3])
    closed = task.path.distance(a[:,3],model.pose(q)[:,3])
    room = min(task.path.clearance(model,b,p,v) for p in nodes[7,11:13])
    align = [task.path.stage.alignment(model,p,points,u,v) for p in (a,b)]
    angles = source.audit.old.stage.original.old.fixture.directions
    tool = all(angles(model,p,u,v)['tool'] for p in (a,b))
    return dict(gap_mm=float(gap),travel_mm=float(travel),closed_mm=float(closed),room_mm=float(room),
        forward=bool((b[:,3]-a[:,3])@v>0.),geometry=bool(task.path.stage.geometry(model,a,points,u,v)['ok']),
        alignment=align,tool=bool(tool))


def admissible(x):
    return bool(x and x['tool'] and x['geometry'] and x['gap_mm']>=.4 and x['room_mm']>.30 and
                x['forward'] and .2<=x['travel_mm']<=2. and 0.<=x['closed_mm']<=.40 and
                len(x['alignment'])==2 and all(a['admissible'] for a in x['alignment']))


def review(n,row,prior,files,model):
    if row is None:
        check(not prior['close'],'missing optical trial')
        return None
    with np.load(verified_file(trial.OUT,n,files,'support.npz'),allow_pickle=False) as raw:
        x,u,v = raw['nodes'],raw['u'],raw['v']
    holds = {}
    for name,i in (('primary',370),('prior',370),('reverse',370),('second',371)):
        event = row[name]
        holds[name] = support.source.review.grade(event['measurement'],x[143],x[i]) if event else None
    close = prior['close']
    plans = dict(original=close['decision']['plan'],**{k:o['plan'] for k,o in row['outcomes'].items()})
    q = np.asarray(close['rows'][TAGS[-1]]['q'])
    paths = {mode:[test_path(plan,q,model,x[t],u,v) for t in (370,371)] for mode,plan in plans.items()}
    return dict(paths=paths,holds=holds)


def confirmed(event,truth):
    if event is None:
        check(truth is None,'score without reading')
        return False
    check(event['accepted']==event['timing']['functional']
          and event['timing']==camera.assess(event['accepted'],event['timing']['ms'])
          and (not event['accepted'] or event['measurement']['action']=='in_band'),'unearned support')
    return bool(event['accepted'] and truth and truth['agrees'] and truth['action']=='in_band')


def summarize(rows,reviews,prior,physical):
    check(list(rows)==list(reviews)==list(prior)==list(physical)==list(SLOTS),'changed group')
    count = {k:dict(proposed=0,verified=0,false_plan=0,original_hold=0,same_pose_hold=0,delayed_hold=0) for k in METHODS}
    status,attempts,wrong = {},dict(prior=0,reverse=0),dict(prior=0,reverse=0)
    for n,r in rows.items():
        ref = reviews[n]
        item = prior[n]['close']
        act = physical[n]
        if r is None:
            check(ref is item is None and not act['issued'],'omitted trial')
            status[n] = None
            continue
        check(act['issued'] and list(ref['paths'])==list(METHODS)
              and list(r['outcomes'])==list(METHODS[1:]) and r['missing']==(r['prior'] is not None),
              'unexpected branch')
        passed = {}
        for tag in ('primary','second','prior','reverse'):
            obs = r[tag]
            passed[tag] = confirmed(obs,ref['holds'][tag])
            if tag in ('primary','second'):
                source_event = item['events'][TAGS[int(tag=='second')]]
                check(all(source_event[k]==obs[k] for k in ('ids','measurement','timing')),
                      'changed primary reading')
            elif obs:
                attempts[tag] += 1
                wrong[tag] += obs['accepted'] and not passed[tag]
                check(not r['primary']['accepted'] and r['primary']['measurement']['action']=='missing'
                      and obs['ids']==r['primary']['ids'] and obs['adjacent']!=r['primary']['adjacent'],
                      'overrode active veto')
        check((r['reverse'] is not None)==(r['missing'] and r['second']['accepted'])
              and (not r['reverse'] or r['reverse']['adjacent']==[r['second']['ids'][1],r['primary']['ids'][1]]),
              'unscheduled or stale reverse pair')
        delayed = passed['reverse' if r['missing'] else 'primary'] and passed['second']
        original = passed['primary'] and passed['second']
        extra = passed['prior' if r['missing'] else 'primary'] and passed['second']
        check(original==act['supported'],'different primary decision')
        status[n] = dict(original=original,same_pose=extra,delayed=delayed,verified=[])
        for mode in METHODS:
            path = item['decision'] if mode=='original' else r['outcomes'][mode]
            ready = path['plan'] is not None
            evidence = ref['paths'][mode]
            check((path['reason'] is None)==ready and len(evidence)==2 and
                  all((p is not None)==ready for p in evidence),'missing decision or snapshot')
            if not ready:
                continue
            report = count[mode]
            report['proposed'] += 1
            verified = act['arrived'] and all(admissible(v) for v in evidence)
            report['verified'] += verified
            report['false_plan'] += not verified
            report['original_hold'] += verified and original
            report['same_pose_hold'] += verified and extra
            report['delayed_hold'] += verified and delayed
            if verified:
                status[n]['verified'].append(mode)
    return dict(results=count,slots=len(rows),episodes=status,attempts=attempts,false_support=wrong,
                independent_trials=0,authority=False,qualification=False,complete_cuts=0,active_recovery=0)


def score(pin):
    def verify():
        start = read(OUT/'start.json')
        report = read(source.OUT/'summary.json')
        check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
              and start==plan(start['parent']) and not (OUT/'scores.json').exists()
              and report['lock']==start['parent'] and report['scores']==sha(source.OUT/'scores.json')
              and report['parent']==sha(FIELD/'summary.json'),'changed scorer or source')
        return sha(source.OUT/'summary.json')
    h = verify()
    prior = read(source.OUT/'predictions.json')['rows']
    physical = read(source.OUT/'summary.json')['results']
    rows = read(OUT/'predictions.json')['rows']
    files = read(trial.OUT/'lock.json')
    model = trial.first.reach.constants()[0]
    reviews = {n:review(n,row,prior[n],files,model) for n,row in rows.items()}
    result = summarize(rows,reviews,prior,physical)
    check(h==verify(),'changed inputs')
    emit(OUT/'scores.json',dict(rows=rows,reviews=reviews))
    emit(OUT/'summary.json',dict(result,parent=h,scores=sha(OUT/'scores.json'),lock=pin))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
