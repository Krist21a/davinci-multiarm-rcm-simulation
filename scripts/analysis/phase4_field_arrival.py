"""Independent pixel replay and two-stage geometry audit of a closed camera-guided approach."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_field_approach_v1 as trial
from run_phase4_field_approach_v1 import HOME,ROOT,DATA,check,read,sha,emit,task,previous,transfer,SLOTS
import phase4_field_temporal as parent
import phase4_field_approach_audit as audit
from phase4_field_temporal import view,camera,lock,verified_file
from phase4_field_approach import axis,KEYS,TAGS,s,support

ID = 'phase4_field_arrival_v1'
OUT = DATA/ID
FIELD = trial.OUT/'field'


def plan(pin):
    raw = sha(trial.OUT/'lock.json')
    check(sha(trial.SPEC)==trial.PIN and sha(FIELD/'lock.json')==pin
          and read(FIELD/'lock.json')==lock(FIELD) and read(FIELD/'start.json')['physical']==raw
          and trial.seal()==read(trial.OUT/'lock.json'),'unsealed visual episode')
    scripts = (trial,transfer,task,axis,support,task.eyes,task.eyes.work,task.framing,view,parent,audit,
               audit.parked,audit.base,s.live,s.tracked,transfer.isolated,task.paired.sensor,task.path)
    files = [Path(__file__),task.WORKER,*(Path(m.__file__) for m in scripts)]
    return dict(id=ID,physical=raw,source=pin,spec=trial.PIN,independent_trials=0,authority=False,
        qualification=False,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design=read(trial.SPEC)['assessment'],
        endpoint='Count both endpoint snapshots, independently bound close images, and no '
        'changes to the cutting topology. The original and two-frame proposals are shadow '
        'comparisons only. Check the actual command against both parked states, all recorded '
        'physical steps, and the near observations. Report optical support separately. '
        'Do not grant opening authority, recovery or qualified cut credit.')


def child(n,d,k,kind,serial,files):
    arrays = view.image(n,k,kind,files)
    tag = d[k+'_'+kind]
    wide = d[k]
    initial = tag['initial']
    size = view.VIEWS[kind]
    close = k in TAGS
    row = wide if close else wide['instant']
    head = wide['proof']['pose'] if close else wide['before']['head']
    family = transfer.NOISE if close or kind=='native' else 353
    check(arrays is not None and tag['key']==k and tag['tick']==row['tick']
          and tag['wide']==wide['digest'] and initial==tag['final']==dict(tag['during'],lens=initial['lens'])
          and not tag['stopped'] and initial['target']==d['third']['render_targets']['wide']
          and initial['head']==d['third']['sensor'] and initial['stamp']==row['stamp']
          and initial['pose']==head and abs(initial['near']-.002)<1.e-7 and abs(initial['far']-.30)<1.e-7
          and task.paired.sensor.matches(initial['lens'],task.paired.sensor.REVIEW)
          and task.paired.sensor.matches(tag['during']['lens'],(*size[:2],np.deg2rad(size[2])))
          and tag['entropy']==[d['seed'],family,serial] and tag['stream']==(1936 if kind=='native' else 1122)
          and tag['valid']==int(arrays[2].sum()) and tag['digest']==camera.optics.fingerprint(arrays)
          and tag['sha256']==files[n+'/'+k+'_'+kind+'.npz']
          and tag['clock']==camera.assess(True,tag['clock']['ms']),'unverified auxiliary optics')
    return arrays


def remote(n,d,wide,files,worker,station,constants):
    if not wide:
        check('approach' not in d,'unseen remote action')
        return dict(items={},choice=None)
    for i,key in enumerate(task.paired.KEYS[:2]):
        for kind in ('native','window'):
            child(n,d,key,kind,i,files)
    probe = d['recheck']
    items,rows = {},{}
    for j,(key,evidence) in enumerate(wide.items(),2):
        arrays = child(n,d,key,'native',j,files)
        child(n,d,key,'window',j,files)
        item = items[key] = task.sample(worker,arrays,evidence['measurement'])
        at = audit.parked.instant(d[key])
        check(d['third']['work']['q']==d['second_park']['q'] and
              d['third']['work']['jaws']==d['second_park']['jaws']==[0.,0.],
              'different parked joints')
        live = probe['items'][key]
        row = rows[key] = task.record(at,j,d[key+'_native'],d[key]['before'],
            d['third']['work']['q'],d['third']['work']['jaws'],item)
        check(row==probe['rows'][key] and item['capture']['result']==live['capture']['result']
              and item['framing']==live['framing'] and live['clock']==camera.assess(True,live['clock']['ms']),
              'different stationary measurement')
        item.update(row=row,online=live['clock'],capture_ms=d[key+'_native']['clock']['ms'])
    start = audit.parked.instant(d[KEYS[0]])
    check((len(items)==2)==(task.schedule(items[KEYS[0]],start) is None),'wrong confirmation schedule')
    decision = parent.decide(items,d['third'],start,*constants[:2])
    check(decision==probe['decision'] and probe['end']==at.tick,'different two-view decision')
    sample = dict(rows=rows,items=items,authority=False,complete=True,end=at.tick,decision=decision)
    choice = transfer.select(sample,d['third'],d['observations']['settled'],station,*constants[:2])
    check(choice==d['approach']['choice'],'changed closed selection')
    return dict(items=items,choice=choice)


def crop(folder,files,tag,digest):
    with np.load(verified_file(folder.parent,folder.name,files,tag+'.npz'),allow_pickle=False) as raw:
        check(raw.files==['rgb','depth','valid'],'unregistered channels')
        arrays = tuple(raw[k] for k in raw.files)
    check(camera.optics.fingerprint(arrays)==digest and np.array_equal(arrays[1]>0.,arrays[2]),
          'changed support frame')
    for a in arrays:
        a.flags.writeable = False
    return support.source.select(arrays[:2],support.source.axes(support.CHOICE))


def comparison(plan,frames,rows,station,reference,model):
    """Decompose the existing two-frame veto without reclassifying any rejected motion."""
    diagnostics = {}
    for k,frame in frames.items():
        try:
            o = task.path.observe(frame,rows[k],station,model,'near')
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            diagnostics[k] = dict(reason=str(exc))
            continue
        angle = task.path.direction_error
        ref = [angle(o[a],b) for a,b in zip(('u','v'),reference['axes'][:2],strict=True)]
        delta = [task.path.distance(o['target'],np.asarray(r['target'])) for r in plan['views']]
        relative = [[angle(o[a],np.asarray(r[a])) for a in ('u','v')] for r in plan['views']]
        pose = model.pose(o['q'])
        seen = pose.copy()
        seen[:,3] = o['tip']
        check(len(delta)==len(relative)==2 and len(ref)==2,'missing angular reference')
        diagnostics[k] = dict(reason=None,uncut_deg=ref,remote_deg=relative,target_mm=delta,
            consistent_uncut=max(ref)<=2.,consistent_remote=max(map(max,relative))<=2.,
            consistent_target=max(delta)<=.40,closed=[dict(
                gap_mm=task.path.clearance(model,p,o['front'],o['v']),
                admissible=task.path.stage.alignment(model,p,o['front'],o['u'],o['v'])['admissible'],
                geometry=task.path.stage.geometry(model,p,o['front'],o['u'],o['v'])['ok'])
                for p in (pose,seen)])
    return diagnostics


def close(n,d,remote,files,worker,ask,station,constants,settings):
    rec = d.get('approach')
    if not rec or not rec['images']:
        return None
    folder = trial.OUT/n
    previous_frame = crop(folder,files,'staged_confirm',d['staged_confirm']['digest'])
    reference = crop(folder,files,'arrival',d['observations']['arrival']['digest'])
    anchor = axis.direction.adjustment.reference.reference(d['observations']['settled'],station)
    plan = remote['choice']['selected']
    far = remote['items']['field_3']['row']
    frames,rows,events = {},{},{}
    for serial,k in enumerate(rec['images'],4):
        full = child(n,d,k,'native',serial,files)
        window = child(n,d,k,'window',serial,files)
        worker.reset()
        frame = frames[k] = task.eyes.capture(worker,full)
        row = rows[k] = rec['rows'][k]
        transfer.pose_tag(d[k+'_native'],row,serial,far)
        check(frame['result']==rec['images'][k]['result'] and row['consumed']==frame['result']['bound']
              and row['steps']==371+serial-4 and frame['result']['digest']==row['digest']
              and np.allclose(row['q'],plan['goal_q'],atol=1.e-6,rtol=0.) and row['jaws']==[0.,0.],
              'different closed readback')
        _,previous_frame,event = support.read(ask,reference,previous_frame,window,True)
        old = rec['hold'][k]
        check(all(old.get(j)==event.get(j) for j in ('adjacent','ids','reply','initial_reply','supplement'))
              and old['timing']==camera.assess(event['timing']['functional'],old['timing']['ms']),
              'different optical support')
        m = event['reply']['current']
        status = support.source.sensor.visibility.inspect(m)
        events[k] = dict(ids=event['ids'],measurement=m['measurement'],action=status['action'],
                         rows=status['rows'],good=status['good'],timing=old['timing'])
    result = None
    if list(frames)==list(TAGS):
        result = transfer.near(plan,frames,rows,far,anchor,*constants,settings)
        check(result==rec['near'] and rec['supported']==all(e['timing']['functional'] for e in events.values()),
              'unreproducible arrival')
    return dict(frames=frames,rows=rows,events=events,decision=result,
                comparison=comparison(plan,frames,rows,far,anchor,constants[0]))


def predict(pin):
    cfg = plan(pin)
    check(not OUT.exists() and not (FIELD/'scores.json').exists(),'freeze before scoring')
    files = read(trial.OUT/'lock.json')
    logs = {n:read(verified_file(trial.OUT,n,files,'run.json')) for n in SLOTS}
    batch = read(trial.OUT/'registration.json')
    constants = trial.first.reach.constants()
    rows = {}
    with patch.multiple(parent,trial=trial,FIELD=FIELD):
        wide = parent.wide_images(files,logs)
    with (patch.object(view,'trial',trial),transfer.isolated.native().channel(*trial.first.archive.constants()) as worker,
          s.live.instruments() as (ask,_)):
        for n,d in logs.items():
            far = remote(n,d,wide[n],files,worker,batch['station'],constants)
            near = close(n,d,far,files,worker,ask,batch['station'],constants,batch['binding']['settings'])
            rows[n] = dict(wide=wide[n],remote=far,close=near)
    check(plan(pin)==cfg and not (FIELD/'scores.json').exists(),'changed observations')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',dict(rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def paired(n,files,old):
    tick = 355+int(SLOTS.index(n)==2)
    a = parent.prefix(previous.OUT,n,old,tick)
    b = parent.prefix(trial.OUT,n,files,tick)
    ids,changed = [],[]
    for key,h in a['images'].items():
        if key.endswith('_native'):
            with (np.load(verified_file(previous.OUT,n,old,key+'.npz'),allow_pickle=False) as first,
                  np.load(verified_file(trial.OUT,n,files,key+'.npz'),allow_pickle=False) as second):
                check(np.array_equal(first['rgb'],second['rgb']) and
                      not np.array_equal(first['depth'],second['depth']) and h!=b['images'][key],
                      'native image mismatch or repeated noise')
            changed.append(key)
        elif h==b['images'][key]:
            ids.append(key)
    return dict(before=a,after=b,matched=ids,new_depth=changed)


def endpoint(x,u,v,model,k,near,station):
    row,event,frame = (near[name][k] for name in ('rows','events','frames'))
    t = row['steps']
    front = x[t-1,5,11:13].mean(0)
    pose = model.pose(np.asarray(row['q']))
    alignment = task.path.stage.alignment(model,pose,front,u,v)
    geometry = task.path.stage.geometry(model,pose,front,u,v)
    support_grade = support.source.review.grade(event['measurement'],x[143],x[t-1])
    try:
        m = task.path.observe(frame,row,station,model,'near')
        observation = dict(front_mm=float(task.path.distance(front,m['front'])),
                           tip_mm=float(task.path.distance(pose[:,3],m['tip'])),
                           prefix=m['prefix'],reason=None)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
        observation = dict(reason=str(exc))
    return dict(alignment=alignment,gap_mm=float(geometry['clearance_mm']),geometry=bool(geometry['ok']),
                optical=observation,support=support_grade)


def review(n,row,record,model,files,old):
    folder = trial.OUT/n
    d = read(verified_file(trial.OUT,n,files,'run.json'))
    result = dict(scenario=record['field']['scenario'],verified=record['verified'],prefix=None,
                  parked={},paths={},motion=record['field'].get('approach'),arrival={})
    if not row['wide']:
        check(not record['verified'],'missing forecast')
        return result
    result['prefix'] = paired(n,files,old)
    choice = row['remote']['choice']
    with np.load(verified_file(trial.OUT,n,files,'support.npz'),allow_pickle=False) as z:
        x,u,v = z['nodes'],z['u'],z['v']
    q = np.asarray(d['second_park']['q'])
    pose = model.pose(q)
    tip = pose[:,3]
    pivot = tip+pose[:,:3]@model.blade_local()[0][0]
    for key,wide in row['wide'].items():
        t = d[key]['instant']['tick']
        R,p = audit.base.framing.projection_context(d,key)[1:]
        projection = audit.base.framing.assess(wide['measurement']['blade'],tip,pivot,R,p)
        ref = view.reference(d,model,x,key,dict(tick=t,projection=projection))
        item = row['remote']['items'][key]
        result['parked'][key] = view.grade(dict(result=item['framing']),'native',ref,wide)
        for method,c in choice['candidates'].items():
            test = parent.certify(c,q,model,x[t-1,5,11:13].mean(0),u,v)
            result['paths'].setdefault(method,[]).append(test)
    if row['close']:
        station = row['remote']['items'][KEYS[-1]]['row']
        for k in row['close']['rows']:
            result['arrival'][k] = endpoint(x,u,v,model,k,row['close'],station)
    return result


def matched(pair):
    if not pair:
        return False
    a,b = pair['before'],pair['after']
    return (all(a[k]==b[k] for k in ('seed','q','jaws','nodes','tcp','tick','ecm')) and
            sorted(pair['matched']+pair['new_depth'])==sorted(a['images'])==sorted(b['images'])
            and len(pair['matched'])==6 and len(pair['new_depth'])==3 and
            all((a['images'][k]!=b['images'][k])==k.endswith('_native') for k in a['images']))


def summarize(rows,reviews):
    check(list(rows)==list(reviews)==list(SLOTS),'missing episode')
    outcomes = {}
    variants = {mode:dict(proposed=0,verified=0,wrong=0) for mode in axis.MODES}
    totals = dict(frames=0,confirmed=0,false_clear=0,near_frames=0,support=0,support_false=0,
                  support_refused=0,native_200_ms=0,reader_200_ms=0)
    for i,(n,row) in enumerate(rows.items()):
        ref = reviews[n]
        items = row['remote']['items']
        choice = row['remote']['choice']
        actual = ref['motion']
        check(list(row['wide'])==list(items)==list(ref['parked'])==list(KEYS[:len(items)])
              and ref['scenario']==trial.live.SCENARIOS[i],'incomplete or mixed reports')
        same = matched(ref['prefix'])
        base = bool(ref['verified'] and same and len(items)==2)
        for k,item in items.items():
            x = ref['parked'][k]
            good = (set(x['error_mm'])==set(view.optics.NAMES) and
                    all(0.<=v<=2. for v in x['error_mm'].values()) and x['required_px'] is not None)
            framed = x['required_px'] is not None and view.optics.clear(x,x['required_px'])
            check(good==x['accurate'] and x['framed']==framed and item['capture_ms']>0.
                  and item['online']==camera.assess(True,item['online']['ms'])
                  and x['confirmed']==(item['framing']['clear'] and good and framed),'unearned framing credit')
            totals['frames'] += 1
            totals['confirmed'] += x['confirmed']
            totals['false_clear'] += item['framing']['clear'] and not x['confirmed']
            totals['native_200_ms'] += item['capture_ms']<=200.
            totals['reader_200_ms'] += item['online']['timely_200_ms']
            base &= x['confirmed']
        status = outcomes[n] = dict(matched=same,issued=False,remote=False,arrived=False,
                                    near=False,supported=False,combined=False)
        if not choice:
            check(not actual and not ref['verified'],'missing selection')
            continue
        check(list(choice['candidates'])==list(ref['paths']) and
              (not ref['paths'] or list(ref['paths'])==list(axis.MODES)),'missing comparator')
        for mode,snapshots in ref['paths'].items():
            candidate = choice['candidates'][mode]
            check(len(snapshots)==2,'omitted parked snapshot')
            ok = all([parent.check_path(x,candidate['eligible']) for x in snapshots])
            if not candidate['eligible']:
                continue
            check(candidate['target']==choice['candidates']['latest']['target'] and
                  candidate['min_clearance_mm']>=.40 and 0.<candidate['travel_mm']<13.,'changed target')
            valid = bool(base and ok)
            variants[mode]['proposed'] += 1
            variants[mode]['verified'] += valid
            variants[mode]['wrong'] += not valid
            if mode=='anchored':
                status['remote'] = valid
        issued = bool(actual and actual['issued'])
        status['issued'] = issued
        check(not ref['verified'] or (actual and issued==(choice['selected'] is not None)),
              'inconsistent physical actuation')
        if not issued:
            check(not ref['verified'] or (choice['reason'] and not row['close'] and not ref['arrival']),
                  'continued on refusal')
            continue
        plan = choice['selected']
        near = row['close']
        check(plan['goal_q']==choice['candidates']['anchored']['goal'] and
              plan['digests']==[items[k]['row']['digest'] for k in KEYS] and
              list(ref['arrival'])==list(near['events'])==list(near['rows'])==list(near['frames'])
              ==list(near['comparison'])==list(TAGS)
              and actual['min_gap_mm']==min(actual['gap_mm']) and
              actual['samples']==len(actual['gap_mm'])==len(actual['remaining_mm'])
              and actual['near']==near['decision']['reason'] and
              actual['supported']==all(e['timing']['functional'] for e in near['events'].values()),
              'inconsistent arrival record')
        arrived = bool(status['remote'] and actual['min_gap_mm']>=.40)
        observed = near['decision']['plan'] is not None
        supported = True
        for j,k in enumerate(TAGS):
            endpoint = ref['arrival'][k]
            event = near['events'][k]
            check(near['rows'][k]['steps']==371+j and
                  near['rows'][k]['digest']==near['frames'][k]['result']['digest'] and
                  event['timing']==camera.assess(event['timing']['functional'],event['timing']['ms']),
                  'unbound near reading')
            arrived &= endpoint['alignment']['admissible'] and endpoint['geometry'] and endpoint['gap_mm']>=.40
            observed &= endpoint['optical'].get('prefix')==5
            good = bool(event['timing']['functional'] and event['good'] and endpoint['support']
                        and endpoint['support']['agrees'])
            supported &= good
            totals['near_frames'] += 1
            totals['support'] += good
            totals['support_false'] += event['timing']['functional'] and not good
            totals['support_refused'] += not event['timing']['functional']
        status.update(arrived=arrived,near=observed,supported=supported,combined=arrived and observed and supported)
    counts = {key:sum(v[key] for v in outcomes.values()) for key in next(iter(outcomes.values()))}
    return dict(results=outcomes,counts=counts,totals=totals,variants=variants,slots=len(rows),
                complete_cuts=0,active_recovery=0,independent_trials=0,authority=False,qualification=False)


def score(pin):
    def verify():
        start = read(OUT/'start.json')
        f = read(FIELD/'summary.json')
        check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
              and start==plan(start['source']) and not (OUT/'scores.json').exists()
              and f['physical']==start['physical'] and f['lock']==start['source']
              and f['scores']==sha(FIELD/'scores.json') and f['transfer_audit']==sha(Path(audit.__file__))
              and sha(previous.OUT/'field/summary.json')==read(trial.SPEC)['previous']
              and sha(previous.OUT/'lock.json')==read(previous.OUT/'field/summary.json')['physical'],
              'changed source or verifier')
        return sha(FIELD/'summary.json')
    baseline = verify()
    rows = read(OUT/'predictions.json')['rows']
    source = read(FIELD/'scores.json')
    files,old = [read(f/'lock.json') for f in (trial.OUT,previous.OUT)]
    model = trial.first.reach.constants()[0]
    reviews = {n:review(n,row,source[n],model,files,old) for n,row in rows.items()}
    report = summarize(rows,reviews)
    check(verify()==baseline,'changed source')
    emit(OUT/'scores.json',dict(rows=rows,reviews=reviews))
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json'),parent=baseline))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
