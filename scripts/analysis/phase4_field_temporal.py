"""Freeze two parked camera readings before evaluating their common closed approach."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_field_recheck_v2 as trial
from run_phase4_field_recheck_v2 import ROOT,HOME,DATA,SLOTS,check,sha,read,emit,previous,task,paired
import phase4_field_recheck_audit as audit
import phase4_field_pair_vision as view
import phase4_field_restart as single
from phase4_view_replay import lock,camera

ID = 'phase4_field_temporal_v1'
OUT = DATA/ID
FIELD = trial.OUT/'field'
KEYS = task.KEYS
KINDS = ('native','window')


def plan(pin):
    check(sha(trial.SPEC)==trial.PIN and sha(FIELD/'lock.json')==pin
          and read(FIELD/'lock.json')==lock(FIELD)
          and read(FIELD/'start.json')['physical']==sha(trial.OUT/'lock.json')
          and trial.seal()==read(trial.OUT/'lock.json'),'unbound recordings')
    sources = [Path(m.__file__) for m in (trial,task,paired,paired.sensor,task.eyes,task.eyes.work,
        task.reader,task.step,task.path,task.path.chart_reader,task.path.stage,task.path.stage.previous,
        task.framing,task.framing.rim,audit,audit.base,audit.base.framing,audit.replay,view,single,
        single.live.sensor,sys.modules['phase4_functional_path'])]
    return dict(id=ID,source=pin,physical=sha(trial.OUT/'lock.json'),spec=trial.PIN,
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in [*sources,Path(__file__),task.WORKER]},
        authority=False,qualification=False,independent_trials=0,
        design=read(trial.SPEC)['temporal'],
        comparator='Do not select a lens from the outcome. The native pair is primary. Evaluate '
        'the original window separately on exactly the exposures triggered by the native observer. '
        'Require exact replay of online native decisions and score the identical proposed endpoint '
        'on both material states. Report individual image proposals for diagnosis only. '
        'Missing observations and refusal never count as a successful pair.')


def verified_file(folder,n,files,name):
    path = folder/n/name
    check(sha(path)==files[n+'/'+name],'unverified '+name)
    return path


def wide_images(files,logs):
    original = read(FIELD/'predictions.json')
    out = {}
    with patch.object(task.reader,'WORKER',task.WORKER),task.reader.channel() as measure:
        for n,d in logs.items():
            group = out[n] = {}
            keys = [k for k in (*paired.KEYS,KEYS[1]) if k in d]
            check(keys[:3]==list(original[n]) and keys==list((*paired.KEYS,KEYS[1])[:len(keys)]),
                  'missing wide image')
            for i,key in enumerate(keys):
                arrays = audit.replay.load(trial.OUT/n,files,key)
                digest = camera.optics.fingerprint(arrays)
                measured = task.step.read_image(measure,i,arrays)
                if i<3:
                    old = original[n][key]
                    check(measured==old['measurement'] and digest==old['digest'],'changed wide prediction')
                else:
                    old = d['recheck']['wide']
                    check(measured==old['result'] and digest==old['digest'],'changed second prediction')
                    audit.sequence(d[KEYS[0]],d[key])
                check(d[key]['digest']==digest,'wrong wide digest')
                if key in KEYS:
                    group[key] = dict(measurement=measured,digest=digest)
    return out


def replay_shot(reader,n,d,key,kind,i,wide,files,model,limits):
    arrays = view.image(n,key,kind,files)
    check(arrays is not None,'missing recorded WORK exposure')
    item = task.sample(reader,arrays,wide['measurement'])
    m = item['capture']['result']
    raw = dict(digest=m['digest'],wide=wide['digest'])
    ms = view.witness(d,key,kind,i,raw,arrays,files,n)
    at = audit.instant(d[key])
    proof = d[key]['before']
    tag = d[key+'_'+kind]
    live = d['recheck']['rows'][key]
    q,jaws = live['q'],live['jaws']
    R,t = camera.check_proof(proof,at,d['third']['render_targets']['wide'])
    check(q==d['third']['work']['q']==d['second_park']['q'] and
          jaws==d['third']['work']['jaws']==d['second_park']['jaws'] and
          np.allclose(jaws,0.,atol=1.e-6,rtol=0.),'changed parked joints')
    if kind=='native':
        row = task.record(at,i,tag,proof,q,jaws,item)
        online = d['recheck']['items'][key]
        check(row==live and online['capture']['result']==m and online['framing']==item['framing']
              and online['clock']==camera.assess(True,online['clock']['ms'])
              and online['capture']['timely_200_ms']==(0.<=online['capture']['ms']<=200.),
              'different online observation')
        item['online'] = online['clock']
    else:
        # The witness above binds the original window receipt to this same wide shutter.
        shutter = dict(sensor=at.sensor,surface=tag['initial']['target'],serial=i,stamp=at.stamp,
                       epoch=at.epoch,role='stationary_window')
        row = dict(shutter=shutter,q=q,jaws=jaws,stamp=at.stamp,steps=at.tick,digest=m['digest'],
                   wide=wide['digest'],consumed=m['bound'],cam_R=R.tolist(),cam_t=t.tolist())
    return dict(item,row=row,capture_ms=ms,solo=single.single(m,q,R,t,model,limits))


def decide(items,anchor,at,model,limits):
    if not items:
        return dict(reason='missing field',plan=None)
    stop = task.schedule(items[KEYS[0]],at)
    if len(items)==1 or stop:
        return dict(reason=stop or 'missing confirmation',plan=None)
    return task.propose(items,{k:item['row'] for k,item in items.items()},anchor,model,limits)


def proposals():
    files = read(trial.OUT/'lock.json')
    logs = {n:read(verified_file(trial.OUT,n,files,'run.json')) for n in SLOTS}
    wide = wide_images(files,logs)
    model,limits = trial.first.reach.constants()[:2]
    rows = {n:dict(wide=wide[n],views={}) for n in SLOTS}
    for kind in KINDS:
        channel = task.eyes.work.channel if kind=='native' else single.live.sensor.channel
        with patch.object(view,'trial',trial),channel(*trial.first.archive.constants()) as reader:
            for n,d in logs.items():
                items = {k:replay_shot(reader,n,d,k,kind,i,w,files,model,limits)
                         for i,(k,w) in enumerate(wide[n].items(),2)}
                at = audit.instant(d[KEYS[0]]) if items else None
                result = decide(items,d.get('third'),at,model,limits)
                if items and kind=='native':
                    check(result==d['recheck']['decision'] and
                          (len(items)==2)==(task.schedule(items[KEYS[0]],at) is None),
                          'different replay decision or unauthorized shutter')
                rows[n]['views'][kind] = dict(items=items,decision=result)
    return rows


def predict(pin):
    start = plan(pin)
    check(not OUT.exists() and not (FIELD/'scores.json').exists(),'must predict first')
    rows = proposals()
    check(start==plan(pin) and not (FIELD/'scores.json').exists(),'changed or scored source')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    emit(OUT/'predictions.json',dict(rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def prefix(folder,n,files,tick):
    d = read(verified_file(folder,n,files,'run.json'))
    with np.load(verified_file(folder,n,files,'support.npz'),allow_pickle=False) as raw:
        check(tick<=len(raw['nodes'])==len(raw['tcp']),'incomplete prefix')
        traces = {k:sha256(np.ascontiguousarray(raw[k][:tick]).tobytes()).hexdigest()
                  for k in ('nodes','tcp')}
    images = {}
    for key in paired.KEYS:
        for suffix in ('','_window','_native'):
            tag = key+suffix
            with np.load(verified_file(folder,n,files,tag+'.npz'),allow_pickle=False) as raw:
                check(raw.files==['rgb','depth','valid'],'unexpected camera fields')
                images[tag] = camera.optics.fingerprint(tuple(raw[k] for k in raw.files))
            check(images[tag]==d[tag]['digest'],'different optical prefix')
    check(tick==d[KEYS[0]]['instant']['tick'],'wrong stopping point')
    return dict(traces,tick=tick,images=images,seed=d['seed'],ecm=d[KEYS[0]]['instant']['ecm'],
                q=d['third']['work']['q'],jaws=d['third']['work']['jaws'])


def certify(proposal,q,model,front,u,v):
    test = single.certify(proposal,q,model,front,u,v)
    if proposal['eligible']:
        pose = model.pose(np.asarray(proposal['goal']))
        test['alignment'] = task.path.stage.alignment(model,pose,front,u,v)
    return test


def review(n,seq,files,old,record,model):
    d = read(verified_file(trial.OUT,n,files,'run.json'))
    field = record['field']
    keys = list(seq['wide'])
    check(field['scenario']==trial.live.SCENARIOS[SLOTS.index(n)] and
          ('extra' in field)==(len(keys)==2) and (keys or not record['verified']),
          'incomplete parent audit')
    result = dict(verified=record['verified'],scenario=field['scenario'],prefix=None,shots={})
    if not keys:
        return result
    tick = d[KEYS[0]]['instant']['tick']
    result['prefix'] = dict(before=prefix(previous.OUT,n,old,tick),after=prefix(trial.OUT,n,files,tick))
    with np.load(verified_file(trial.OUT,n,files,'support.npz'),allow_pickle=False) as archive:
        x,u,v = archive['nodes'],archive['u'],archive['v']
    pose = model.pose(np.asarray(d['second_park']['q']))
    tip = pose[:,3]
    pivot = tip+pose[:,:3]@model.blade_local()[0][0]
    for i,(key,wide) in enumerate(seq['wide'].items()):
        t = d[key]['instant']['tick']
        R,p = audit.base.framing.projection_context(d,key)[1:]
        projection = audit.base.framing.assess(wide['measurement']['blade'],tip,pivot,R,p)
        check(t==tick+i<=len(x) and
              (field['extra']['digest']==wide['digest'] and field['extra']['tick']==t if i
               else field['shots'][2]['projection']==projection),'unverified field instant')
        ref = view.reference(d,model,x,key,dict(tick=t,projection=projection))
        front = x[t-1,5,11:13].mean(0)
        group = result['shots'][key] = {}
        for kind,variant in seq['views'].items():
            item = variant['items'][key]
            qa = np.asarray(item['row']['q'])
            fit = view.grade(dict(result=item['framing']),kind,ref,wide)
            plan = variant['decision']['plan']
            proposal = dict(eligible=plan is not None,goal=plan['goal_q'] if plan else None)
            group[kind] = dict(framing=fit,solo=certify(item['solo'],qa,model,front,u,v),
                               common=certify(proposal,qa,model,front,u,v))
    return result


def check_path(test,eligible):
    if not eligible:
        check(test==dict(verified=False),'credit without proposal')
        return False
    a = test['alignment']
    aligned = max(a[k] for k in ('shaft_deg','hinge_deg','blade_deg'))<=5. and a['lateral_mm']<=1.5
    check(aligned==a['admissible']==test['aligned'] and
          test['verified']==(test['geometry'] and aligned and test['gap_mm']>=.40),
          'incorrect path credit')
    return test['verified']


def check_shot(item,ref,wide,plan):
    row = item['row']
    obs = item['framing']
    meas = item['capture']
    check(row['digest']==meas['result']['digest'] and row['wide']==wide['digest']
          and row['consumed']==meas['result']['bound'] and row['shutter']['stamp']==row['stamp']
          and item['capture_ms']>=0. and meas['ms']>=0.
          and meas['timely_200_ms']==(meas['ms']<=200.)
          and item['clock']==camera.assess(True,item['clock']['ms'])
          and not obs['authority'],'invalid reading')
    frame = ref['framing']
    accurate = frame['required_px'] is not None and set(frame['error_mm'])==set(view.optics.NAMES) and all(
        0.<=v<=2. for v in frame['error_mm'].values())
    clear = frame['required_px'] is not None and view.optics.clear(frame,frame['required_px'])
    check(frame['accurate']==accurate and frame['framed']==clear and
          frame['confirmed']==(obs['clear'] and clear and accurate),'incorrect framing credit')
    check_path(ref['solo'],item['solo']['eligible'])
    check_path(ref['common'],plan is not None)


def summarize(rows,reviews):
    check(list(rows)==list(reviews)==list(SLOTS),'missing trial')
    matched = {}
    for i,(n,seq) in enumerate(rows.items()):
        review = reviews[n]
        keys = list(seq['wide'])
        check(keys==list(review['shots'])==list(KEYS[:len(keys)])
              and list(seq['views'])==list(KINDS) and review['scenario']==trial.live.SCENARIOS[i]
              and (keys or not review['verified']),'missing field')
        pair = review['prefix']
        matched[n] = bool(pair and pair['before']==pair['after'] and
            pair['before']['seed']==4241232+i and pair['before']['tick']==355+int(i==2)
            and len(pair['before']['images'])==9)
    totals = {}
    for kind in KINDS:
        shots = confirmed = false = plans = wrong = count = capture = reader = solo = 0
        post = {}
        for n,seq in rows.items():
            review = reviews[n]
            variant = seq['views'][kind]
            items,decision = variant['items'],variant['decision']
            plan = decision['plan']
            check(list(items)==list(seq['wide']) and (decision['reason'] is None)==(plan is not None),
                  'incorrect path status')
            good = bool(plan and matched[n] and review['verified'])
            count += len(items)==2
            if plan:
                a,b = [items[k]['row'] for k in KEYS]
                check(all(task.refusal(x) is None for x in items.values())
                      and plan['prefix']==5 and plan['digests']==[a['digest'],b['digest']]
                      and len(set(plan['digests']+[a['wide'],b['wide']]))==4
                      and a['steps']+1==b['steps']==plan['steps'] and plan['stamp']==b['stamp']
                      and abs(b['stamp']-a['stamp']-.05)<1.e-7 and a['q']==b['q']==plan['start_q']
                      and a['jaws']==b['jaws'] and 0.<=plan['repeat_mm']<=.40
                      and 0.<plan['travel_mm']<13. and plan['min_clearance_mm']>=.40,
                      'unverified paired path')
                plans += 1
            for key,item in items.items():
                ref = review['shots'][key][kind]
                check_shot(item,ref,seq['wide'][key],plan)
                shots += 1
                yes = ref['framing']['confirmed']
                confirmed += yes
                false += item['framing']['clear'] and not yes
                good &= yes and ref['common']['verified']
                solo += yes and ref['solo']['verified']
                capture += item['capture_ms']<=200.
                reader += item['clock']['timely_200_ms']
            post[n] = good
            wrong += plan is not None and not good
        totals[kind] = dict(shots=shots,missing=2*len(rows)-shots,confirmed=confirmed,false_clear=false,
            pairs=count,proposals=plans,verified=sum(post.values()),false_plan=wrong,solo_verified=solo,
            post=post,capture_200_ms=capture,reader_200_ms=reader,
            screen=all(post[n] for n in SLOTS[:2]) and not false and not wrong and all(matched.values()))
    return dict(results=totals,matched=matched,slots=len(rows),authority=False,qualification=False,
                independent_trials=0,active_recovery=0,complete_cuts=0)


def score(pin):
    def verify():
        start = read(OUT/'start.json')
        s = read(FIELD/'summary.json')
        check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
              and start==plan(start['source']) and not (OUT/'scores.json').exists()
              and s['physical']==start['physical'] and s['lock']==start['source']
              and s['scores']==sha(FIELD/'scores.json') and s['extension']==sha(Path(audit.__file__))
              and sha(previous.OUT/'field/summary.json')==read(trial.SPEC)['previous']
              and sha(previous.OUT/'lock.json')==read(previous.OUT/'field/summary.json')['physical'],
              'changed sealed predictions or parent')
        return sha(FIELD/'summary.json')
    parent = verify()
    rows = read(OUT/'predictions.json')['rows']
    records = read(FIELD/'scores.json')
    files,old = [read(f/'lock.json') for f in (trial.OUT,previous.OUT)]
    model = trial.first.reach.constants()[0]
    reviews = {n:review(n,seq,files,old,records[n],model) for n,seq in rows.items()}
    report = summarize(rows,reviews)
    check(verify()==parent,'changed sealed sources')
    emit(OUT/'scores.json',dict(rows=rows,reviews=reviews))
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json'),parent=parent))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply optical seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
