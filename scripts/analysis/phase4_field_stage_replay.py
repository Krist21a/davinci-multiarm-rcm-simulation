"""Independent camera-only replay, then audit both material states at each closed placement."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_field_stage_v1 as trial
import phase4_field_stage_audit as audit
import phase4_field_arrival as arrival
import phase4_field_placement_study as prior
from run_phase4_field_stage_v1 import (ROOT,HOME,DATA,SLOTS,read,sha,check,emit,previous,transfer,task)
from phase4_field_stage import s,KEYS,TAGS,STAGE,SHOTS,TIMES,control,support,full_wall
from phase4_field_arrival import parent,camera,lock,view,verified_file,child,crop

ID = 'phase4_field_stage_replay_v1'
OUT = DATA/ID
FIELD = trial.OUT/'field'


def plan(pin):
    check(sha(trial.SPEC)==trial.PIN and sha(FIELD/'lock.json')==pin and read(FIELD/'lock.json')==lock(FIELD)
          and read(FIELD/'start.json')['physical']==sha(trial.OUT/'lock.json')
          and trial.seal()==read(trial.OUT/'lock.json'),'changed episode')
    modules = (trial,audit,arrival,prior,transfer,transfer.old,control,full_wall,s,s.live,task,task.eyes,
               task.eyes.work,parent,view,transfer.direction,control.placement,support,audit.base)
    sources = [Path(__file__),task.WORKER,*[Path(x.__file__) for x in modules]]
    return dict(id=ID,source=pin,physical=sha(trial.OUT/'lock.json'),spec=trial.PIN,
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
        design=read(trial.SPEC)['assessment'],independent_trials=0,authority=False,qualification=False,
        secondary='Replay the existing advance limiter on an isolated optical history. Never issue a command.')


def hold(event,actual):
    check(all(event.get(k)==actual.get(k) for k in ('ids','reply','initial_reply','adjacent','supplement')) and
          actual['timing']==camera.assess(event['timing']['functional'],actual['timing']['ms']),
          'different support result')
    return prior.span(actual)


def observe(n,d,far,near,files,wall,ask,batch,constants):
    if not near:
        check('placement' not in d,'unbound adjustment')
        return None
    origin = batch['station']
    uncut = d['observations']['settled']
    station = far['items'][KEYS[-1]]['row']
    stage = d['placement']
    rec = d['approach']
    ref = crop(trial.OUT/n,files,'arrival',d['observations']['arrival']['digest'])
    windows,photos,rows,events = {},{},{},{}
    keys = SHOTS if stage['action'] else TAGS
    check(list(stage['images'])==list(keys) and not stage['open_authority'],'changed schedule')
    for i,k in enumerate(keys):
        with patch.object(arrival,'TAGS',SHOTS):
            native = child(n,d,k,'native',i+4,files)
            window = windows[k] = child(n,d,k,'window',i+4,files)
        wall.reset()
        photo = photos[k] = task.eyes.capture(wall,native)
        m = photo['result']
        old = (rec if i<2 else stage)['rows'][k]
        check(m==stage['images'][k]['result'] and m['digest']==old['digest'] and old['steps']==TIMES[i],
              'different native wall result')
        row = rows[k] = dict(old,consumed=m['bound'])
        transfer.pose_tag(d[k+'_native'],row,4+i,station)
        if i<2:
            check(near['rows'][k]==old,'changed baseline observation')
        else:
            check(old==row,'unmatched staged image')
            last = support.source.select(windows[keys[i-1]][:2],support.source.axes(support.CHOICE))
            _,_,event = support.read(ask,ref,last,window,True)
            events[k] = hold(event,stage['hold'][k])
    source = {k:windows[k] for k in TAGS}
    reverse = control.reverse(rec['rows'],*rec['hold'].values(),source,ask,ref)
    check((reverse is None)==(stage['reverse'] is None),'changed reverse schedule')
    recovered = hold(reverse,stage['reverse']) if reverse else None
    first = {k:photos[k] for k in TAGS}
    record = dict(rec,choice=far['choice'],rows={k:rows[k] for k in TAGS})
    selectors = {k:v['row'] for k,v in far['items'].items()}
    selection = transfer.decision(selectors,uncut,origin,record,first,reverse,constants,batch['binding']['settings'])
    action = selection['reason'] is None
    check(dict(selection,issued=action)==stage['decision'] and action==bool(stage['action']),
          'unmatched adjustment decision')
    result = None
    if action:
        trial_stage = dict(images=photos,rows={k:rows[k] for k in STAGE},decision=dict(selection,issued=True),
                           hold={k:dict(timing=events[k]['timing']) for k in STAGE})
        result = transfer.staged(uncut,origin,station,record,trial_stage,constants)
    check(result==stage['staged'],'different final pose decision')
    return dict(wall=photos,rows=rows,decision=selection,reverse=recovered,holds=events,staged=result)


def reservation(d,batch,second,pairs,row,model):
    """Run the existing one-use limiter on a fresh replay of the three optical verdicts."""
    extra = row['placement']
    if not extra or not extra['staged'] or extra['staged']['reason'] is not None:
        return None
    chain,base = audit.chain,audit.base
    host = chain.paired.host
    instances = []

    class Recorded(host.Veto):
        def __init__(self,*args):
            super().__init__(*args)
            instances.append(self)

    with (patch.object(host,'Veto',Recorded),patch.object(chain,'station',base.station),
          chain.entry.development(),base.current.development(),base.session.native.development(),
          audit.audit.paused.development(),patch.object(trial.gate,'valid',base.live.functional),
          patch.dict(audit.old.shutter.VIEWS,work=audit.old.window.VIEW),
          patch.dict(audit.old.host.packet.VIEWS,work=audit.old.window.VIEW)):
        visits = audit.audit.decisions(trial,batch,d,second,pairs)
        check(len(instances)==1 and len(visits)==3 and all(v['matched'] for v in visits.values())
              and instances[0].phase=='advance' and instances[0].last.closures==2,
              'missing replayed review')
        veto = instances[0]
        try:
            proposal = chain.progress.reserve(veto,extra['staged']['proof'],
                [extra['wall'][k] for k in STAGE],[extra['rows'][k] for k in STAGE],
                row['remote']['items'][KEYS[-1]]['row'],model)
        except (chain.paired.fsm.Stop,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            check(veto.phase=='stopped','advance veto remained available')
            return dict(reason=str(exc),proposal=None)
        check(veto.phase=='review','unconsumed replay')
        return dict(reason=None,proposal=proposal)


def predict(pin):
    cfg = plan(pin)
    check(not OUT.exists() and not (FIELD/'scores.json').exists(),'predict before scoring')
    files = read(trial.OUT/'lock.json')
    batch = read(trial.OUT/'registration.json')
    constants = trial.first.reach.constants()
    logs = {n:read(verified_file(trial.OUT,n,files,'run.json')) for n in SLOTS}
    with patch.multiple(parent,trial=trial,FIELD=FIELD):
        wide = parent.wide_images(files,logs)
    rows = {}
    with (patch.object(arrival,'trial',trial),patch.object(view,'trial',trial),
          transfer.old.isolated.native().channel(*trial.first.archive.constants()) as worker,
          full_wall.channel(*trial.first.archive.constants()) as wall,s.live.instruments() as (ask,_)):
        for n,d in logs.items():
            remote = arrival.remote(n,d,wide[n],files,worker,batch['station'],constants)
            near = arrival.close(n,d,remote,files,worker,ask,batch['station'],constants,batch['binding']['settings'])
            extra = observe(n,d,remote,near,files,wall,ask,batch,constants)
            rows[n] = dict(wide=wide[n],remote=remote,close=near,placement=extra)
    archive,_,measured,pairs,_ = audit.replay.verify(trial,pin)
    check(archive==batch,'changed acquisition')
    for n,row in rows.items():
        row['reservation'] = reservation(logs[n],batch,measured[n],pairs[n],row,constants[0])
    check(cfg==plan(pin) and not (FIELD/'scores.json').exists(),'changed source or early scoring')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',dict(rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def paired(n,files,old,near):
    stop = 372 if near else 357
    parts = []
    keys = ['field_reference','field_1','field_2']+(['field_3',*TAGS] if near else [])
    for root,lockfile in ((previous.OUT,old),(trial.OUT,files)):
        d = read(verified_file(root,n,lockfile,'run.json'))
        with np.load(verified_file(root,n,lockfile,'support.npz'),allow_pickle=False) as raw:
            check(len(raw['nodes'])>=stop and len(raw['tcp'])>=stop,'missing paired states')
            part = {k:sha256(np.ascontiguousarray(raw[k][:stop]).tobytes()).hexdigest() for k in ('nodes','tcp')}
        digests = {}
        for k in keys:
            for suffix in ('','_window','_native'):
                tag = k+suffix
                with np.load(verified_file(root,n,lockfile,tag+'.npz'),allow_pickle=False) as raw:
                    check(raw.files==['rgb','depth','valid'],'unexpected auxiliary fields')
                    digests[tag] = camera.optics.fingerprint(tuple(raw[x] for x in raw.files))
                check(digests[tag]==d[tag]['digest'],'different paired exposure')
        action = d['approach']
        joints = [{key:r[key] for key in ('step','ecm','q','jaws','stamp')} for r in action['trace'][:16]]
        parts.append(dict(part,seed=d['seed'],choice=action['choice'],action=action['action'],joints=joints,
                          images=digests,tick=stop))
    return dict(matched=parts[0]==parts[1],states=parts)


def review(n,row,files,old,model):
    result = dict(paired=paired(n,files,old,bool(row['close'])),reverse=None,paths={},endpoints={})
    extra = row['placement']
    if not extra:
        return result
    with np.load(verified_file(trial.OUT,n,files,'support.npz'),allow_pickle=False) as raw:
        x,u,v = raw['nodes'],raw['u'],raw['v']
    recovery = extra['reverse']
    if recovery:
        result['reverse'] = support.source.review.grade(recovery['measurement'],x[143],x[370])
    plan = extra['decision']['candidate']
    if plan is None:
        return result
    station = row['remote']['items'][KEYS[-1]]['row']
    q = np.asarray(extra['rows'][TAGS[-1]]['q'])
    for j,k in enumerate(extra['rows']):
        t = TIMES[j]
        result['paths'][k] = prior.test_path(plan,q,model,x[t-1],u,v)
        if k in STAGE:
            hold = extra['holds'][k]
            near = dict(rows=extra['rows'],events={k:hold},frames=extra['wall'])
            result['endpoints'][k] = arrival.endpoint(x,u,v,model,k,near,station)
    return result


def summarize(rows,reviews,base):
    check(list(rows)==list(reviews)==list(base['results'])==list(SLOTS),'wrong sequence')
    outcomes = {}
    counts = dict(limiter=0,paired=0,adjustments=0,arrived=0,confirmed=0,recovered=0,false_support=0,
                  false_plan=0,work=0,staged_support=0,wall_200_ms=0)
    for n,row in rows.items():
        x = reviews[n]
        before,after = x['paired']['states']
        same = x['paired']['matched']
        check(same==(before==after) and len(after['images'])==(18 if row['close'] else 9)
              and after['tick']==(372 if row['close'] else 357),'invalid paired credit')
        counts['paired'] += same
        b = base['results'][n]
        data = row['placement']
        active = reviews[n]['baseline']['motion']
        outcome = outcomes[n] = dict(matched=same,approach=b['arrived'],placed=False,
                                    near_support=False,stage_support=False,confirmed=False,limiter=False)
        reserve = row['reservation']
        check((reserve is not None)==bool(data and data['staged'] and data['staged']['reason'] is None),
              'unexpected reservation check')
        if not data:
            check(not b['issued'] and not x['paths'] and not x['endpoints'],'missing placement')
            continue
        selection = data['decision']
        issued = selection['reason'] is None
        movement = active['correction']
        keys = SHOTS if issued else TAGS
        check(active['issued'] and issued==bool(movement) and active['reason']==selection['reason']
              and list(data['rows'])==list(data['wall'])==list(keys)
              and list(data['holds'])==list(x['endpoints'])==(list(STAGE) if issued else [])
              and list(x['paths'])==(list(keys) if selection['candidate'] else [])
              and (data['staged'] is not None)==issued,'inconsistent command')
        events = row['close']['events']
        initial = reviews[n]['baseline']['arrival']
        recovered = prior.confirmed(data['reverse'],x['reverse'])
        if data['reverse']:
            check(events[TAGS[0]]['action']=='missing' and events[TAGS[-1]]['good']
                  and data['reverse']['ids']==events[TAGS[0]]['ids']
                  and data['reverse']['adjacent']==[events[k]['ids'][1] for k in TAGS[::-1]],
                  'incorrect delayed flow')
            counts['recovered'] += recovered
            counts['false_support'] += data['reverse']['accepted'] and not recovered
        good = []
        for i,k in enumerate(keys):
            f,r = data['wall'][k],data['rows'][k]
            check(f['result']['digest']==r['digest'] and r['steps']==TIMES[i] and
                  f['timely_200_ms']==(0.<=f['ms']<=200.) and r['shutter']['serial']==i+4
                  and r['shutter']['stamp']==r['stamp'],'unbound full image')
            counts['work'] += 1
            counts['wall_200_ms'] += f['timely_200_ms']
            if i<2:
                truth = initial[k]['support']
                good.append(bool(events[k]['timing']['functional'] and events[k]['good'] and truth
                                 and truth['agrees']) or (i==0 and recovered))
            else:
                value = prior.confirmed(data['holds'][k],x['endpoints'][k]['support'])
                counts['staged_support'] += value
                counts['false_support'] += data['holds'][k]['accepted'] and not value
                good.append(value)
        outcome['near_support'] = all(good[:2])
        check(issued==(selection['supported'] and selection['candidate'] is not None)
              and not selection['issued'],'invalid visual authority')
        if not issued:
            continue
        counts['adjustments'] += 1
        check(movement['reason']==data['staged']['reason'] and
              movement['q']==selection['candidate']['goal_q'] and
              movement['min_gap_mm']==min(movement['gap_mm']) and
              all(np.allclose(data['rows'][k]['q'],movement['q'],atol=1.e-6,rtol=0.) for k in STAGE),
              'different executed adjustment')
        path_ok = all(prior.admissible(p) for p in x['paths'].values())
        counts['false_plan'] += not path_ok
        ok = all(y['alignment']['admissible'] and y['geometry'] and y['gap_mm']>=.40
                 for y in x['endpoints'].values())
        placed = bool(b['arrived'] and same and outcome['near_support'] and
                      active['overall_mm']>=.40 and movement['min_gap_mm']>=.40 and ok and path_ok)
        outcome.update(placed=placed,stage_support=all(good[2:]))
        counts['arrived'] += placed
        proof = data['staged']['proof']
        if proof:
            check(proof['ids'][:4]==[data['rows'][k]['digest'] for k in SHOTS]
                  and proof['end_q']==selection['candidate']['candidates'][-1]['hypothetical_q'],
                  'changed optical endpoint')
        confirmed = bool(placed and all(good) and proof and data['staged']['reason'] is None and
                         all(x['endpoints'][k]['optical'].get('prefix')==5 for k in STAGE))
        outcome['confirmed'] = confirmed
        counts['confirmed'] += confirmed
        if reserve:
            token = reserve['proposal']
            check((reserve['reason'] is None)==bool(token),'missing limiting result')
            if token:
                check(token['digests']==[data['rows'][k]['digest'] for k in STAGE] and
                      token['prefix']==5 and token['closures']==2 and token['stamp']==proof['stamp']
                      and token['start_q']==proof['q'] and token['end_q']==proof['end_q']
                      and 0.<token['forward_mm']<=token['cap_mm'] and token['room_mm']>0.,
                      'unsupported reservation')
                counts['limiter'] += confirmed
                outcome['limiter'] = confirmed
    return dict(results=outcomes,counts=counts,baseline=base,independent_trials=0,complete_cuts=0,
                qualification=False,authority=False,active_recovery=0)


def score(pin):
    def verify():
        start = read(OUT/'start.json')
        f = read(FIELD/'summary.json')
        check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
              and start==plan(start['source']) and not (OUT/'scores.json').exists()
              and f['physical']==start['physical'] and f['lock']==start['source']
              and f['scores']==sha(FIELD/'scores.json') and f['stage_audit']==sha(Path(audit.__file__))
              and sha(previous.OUT/'field/summary.json')==read(trial.SPEC)['previous']
              and sha(previous.OUT/'lock.json')==read(previous.OUT/'field/summary.json')['physical']
              and sha(arrival.previous.OUT/'field/summary.json')==read(previous.SPEC)['previous']
              and sha(arrival.previous.OUT/'lock.json')==read(arrival.previous.OUT/'field/summary.json')['physical'],
              'changed assessment or paired source')
        return sha(FIELD/'summary.json')
    h = verify()
    rows = read(OUT/'predictions.json')['rows']
    source = read(FIELD/'scores.json')
    files,old,initial = [read(f/'lock.json') for f in (trial.OUT,previous.OUT,arrival.previous.OUT)]
    model = trial.first.reach.constants()[0]
    with patch.object(arrival,'trial',trial):
        reference = {n:arrival.review(n,row,source[n],model,files,initial) for n,row in rows.items()}
    base = arrival.summarize(rows,reference)
    reviews = {n:dict(review(n,row,files,old,model),baseline=reference[n]) for n,row in rows.items()}
    summary = summarize(rows,reviews,base)
    check(h==verify(),'changed source')
    emit(OUT/'scores.json',dict(rows=rows,reviews=reviews))
    emit(OUT/'summary.json',dict(summary,parent=h,scores=sha(OUT/'scores.json'),lock=pin))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
