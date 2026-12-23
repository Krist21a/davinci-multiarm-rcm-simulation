"""Audit the first closed-arrival dispatch error separately from optical refusal or physical damage."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_field_bite_history as history
import phase4_field_arrival as arrival
import phase4_field_stage_audit as prior
from phase4_field_bite_history import SLOTS,ARMS,old,chain,parked,base,check,sha,read,replay
from phase4_field_arrival import parent,view,verified_file,lock

ERROR = 'not an adjustment receipt'


def plan(exp):
    root = exp.OUT
    field = root/'field'
    check(read(field/'lock.json')==lock(field) and read(field/'start.json')['physical']==sha(root/'lock.json')
          and read(root/'lock.json')==exp.seal() and sha(exp.SPEC)==exp.PIN,'unsealed observations')
    return dict(id=exp.ID,field=sha(field/'lock.json'),physical=sha(root/'lock.json'),spec=exp.PIN,
        inputs={p.relative_to(exp.ROOT).as_posix():sha(p) for p in
                [Path(__file__),*[Path(m.__file__) for m in (history,arrival,prior,parent,view,chain,parked)]]},
        authority=False,independent_trials=0,qualification=False)


def predict(exp,pin):
    out = exp.OUT/'remote'
    check(not out.exists() and not (exp.OUT/'field/scores.json').exists(),'duplicate predictions')
    with redirect_stdout(StringIO()):
        parked.predict(exp,pin)
    start = plan(exp)
    batch = read(exp.OUT/'registration.json')
    files = read(exp.OUT/'lock.json')
    logs = {n:read(verified_file(exp.OUT,n,files,'run.json')) for n in SLOTS}
    constants = exp.first.reach.constants()
    with patch.multiple(parent,trial=exp,FIELD=exp.OUT/'field'):
        wide = parent.wide_images(files,logs)
    with (patch.object(arrival,'trial',exp),patch.object(view,'trial',exp),
          exp.transfer.old.isolated.native().channel(*exp.first.archive.constants()) as worker):
        rows = {n:arrival.remote(n,d,wide[n],files,worker,batch['station'],constants) for n,d in logs.items()}
    check(start==plan(exp) and not (exp.OUT/'field/scores.json').exists(),'changed source')
    out.mkdir(exist_ok=False)
    exp.emit(out/'start.json',start)
    exp.emit(out/'predictions.json',rows)
    exp.emit(out/'lock.json',lock(out))
    print('seal',sha(out/'lock.json'),flush=True)


def review(exp,d,r,files,folder,remote,observed,nodes,tcp,condition,model,limits):
    rec = d['approach']
    choice = remote['choice']
    selected = choice['selected']
    check(rec['choice']==choice and d['closed'] and not d['ready'] and d['closures']==2
          and not d.get('camera_stroke') and not d['cycles'] and not rec['images'] and not rec['hold']
          and not rec['rows'] and not rec['positions'] and not rec['open_authority']
          and all(k not in d for k in (*exp.transfer.stage.SHOTS,*exp.transfer.NAMES)),
          'extra action after stop')
    if not selected:
        field = prior.field(d,r,observed,files,folder,model,condition,nodes,tcp)
        check(r['passed'] and len(r['moves'])==13 and field['confirmed'] and not field['approach']['issued']
              and len(nodes)==357 and choice['reason'],'unexplained refusal')
        exp.at(exp.sensor.validate_camera(d['station_audit']),read(exp.OUT/'registration.json')['station'])
        return dict(kind='optical',reason=choice['reason'],frames=0,steps=len(nodes),field=field)
    a = rec['action']
    stage = d['placement']
    check(r['phase']=='closed_arrival_review' and not r['passed'] and r['error']==ERROR
          and 'phase4_field_bite.py' in r['traceback'] and 'super().acquire_near' in r['traceback']
          and 'phase4_field_stage.py' in r['traceback'] and len(nodes)==371 and not rec['complete']
          and stage==dict(action=None,images={},rows={},positions=[],hold={},witnesses=[],complete=False,
                          open_authority=False,staged=None) and len(rec['trace'])==15
          and len(r['moves'])==14 and a['position']==15 and a['serial']==20 and a['steps']==371
          and a['before']==d['third']['guards'][-1]['arms'] and all(a['before'][k]==a['after'][k] for k in ARMS)
          and r['moves'][-1]==dict(q=selected['goal_q'],closed=True,accepted=True)
          and a['issued'] and a['name']=='setToolPose' and a['value']==selected['goal_q']
          and a['start']==selected['stamp']==r['monitor'][355]['time_s'] and a['end']==r['monitor'][370]['time_s']
          and a['digests']==selected['digests']==[d[k+'_native']['digest'] for k in exp.transfer.KEYS]
          and r['checkpoints']['visual_closed_arrival']['edges']==r['checkpoints']['visual_field']['edges'],
          'different dispatch failure')
    # The field checkpoint was already complete. Its own verifier predates the later approach.
    check(d['field']['complete'] and d['field']['steps']==356,'unconfirmed camera step')
    with patch.object(parked,'moves',prior.moves):
        field = parked.field(d,dict(r,passed=d['field']['complete']),observed,files,folder,model,condition,
                             nodes[:356],tcp[:356])
    at = parked.instant(d['field_3'])
    for t,x in enumerate(rec['trace'],357):
        check(x['step']==t and x['stamp']==r['monitor'][t-1]['time_s'] and x['serial']==20
              and x['ecm']==list(at.ecm) and x['jaws']==[0.,0.]
              and exp.transfer.stage.path.geo.in_limits(np.asarray(x['q']),limits,3.),'wrong approach')
    check(np.allclose(rec['trace'][-1]['q'],selected['goal_q'],rtol=0.,atol=1.e-6)
          and np.allclose(tcp[352:],tcp[352],rtol=0.,atol=1.e-7) and field['confirmed'],'wrong stop')
    return dict(kind='dispatch',reason=r['error'],frames=0,steps=371,field=field,serial=a['serial'])


def summarize(rows):
    check(list(rows)==list(SLOTS),'missing trial')
    counts = dict(steps=0,paired=0,matched_files=0,dispatch=0,optical=0,safe=0,closures=0,off_axis=0,exact_two=0)
    result = {}
    for n,r in rows.items():
        status,pair,s,damage = r['stop'],r['paired'],r['support'],r['damage']
        error = status['kind']=='dispatch'
        check(status['kind'] in ('dispatch','optical') and status['reason'] and not status['frames']
              and status['steps']==s['steps']==pair['tick']==(371 if error else 357)
              and pair['matched']==(pair['states'] and pair['commands'] and 0<pair['identical']==pair['images'])
              and r['closures']==len(damage['events'])==2 and status['field']['confirmed']
              and (error and status['reason']==r['error']==ERROR and status['serial']==20
                   and r['outcome']=='rejected' or not error and r['outcome']=='completed'),
              'unverified failure classification')
        counts['steps'] += s['steps']
        counts['safe'] += s['safe']
        counts['paired'] += pair['matched']
        counts['matched_files'] += pair['identical']
        counts[status['kind']] += 1
        counts['closures'] += r['closures']
        counts['off_axis'] += len(damage['off_centre'])
        counts['exact_two'] += bool(damage['exact'] and damage['lost']==10 and not damage['off_centre']
                                    and all(v['passed'] for v in damage['events']))
        result[n] = dict(kind=status['kind'],reason=status['reason'],steps=s['steps'],matched=pair['matched'])
    return dict(counts,results=result,third=0,complete_cuts=0,authority=False,qualification=False,independent_trials=0)


def score(exp,pin):
    root = exp.OUT/'remote'
    out = exp.OUT/'field'
    def verify():
        start = read(root/'start.json')
        parent = exp.previous.OUT/'field'
        item = read(parent/'summary.json')
        check(start==plan(exp) and sha(root/'lock.json')==pin and read(root/'lock.json')==lock(root)
              and sha(parent/'summary.json')==read(exp.SPEC)['previous'] and sha(parent/'scores.json')==item['scores']
              and sha(exp.previous.OUT/'lock.json')==item['physical'] and not (out/'scores.json').exists()
              and all(sha(exp.ROOT/k)==v for k,v in read(exp.OUT/'registration.json')['acquisition_sources'].items()),
              'unsealed study')
        return start['field']
    field = verify()
    batch,first,second,pairs,repeat = replay.verify(exp,field)
    cases = base.session.conditions(batch)
    files = read(exp.OUT/'lock.json')
    remote = read(root/'predictions.json')
    runtime = old.stage.native.LuaRuntime()
    model,limits,_ = exp.first.reach.constants()
    rows = {}
    for n in SLOTS:
        folder = exp.OUT/n
        d,r = read(folder/'run.json'),read(folder/'result.json')
        stats,nodes,tcp,axes = history.trace(folder,d,r,batch)
        pair = history.pairing(exp,n,d,r,nodes,tcp,axes)
        initial = history.prefix(exp,folder,batch,d,r,nodes,axes,first[n],second[n],pairs[n],runtime)
        stop = review(exp,d,r,files,folder,remote[n],repeat[n],nodes,tcp,cases[n],model,limits)
        damage = chain.damage(exp,folder,d,r,nodes,axes)
        rows[n] = dict(initial,outcome=r['outcome'],error=r.get('error'),support=stats,closures=d['closures'],
                       stop=stop,damage=damage,paired=pair)
    result = summarize(rows)
    check(verify()==field,'changed predictions')
    exp.emit(out/'scores.json',rows)
    exp.emit(out/'summary.json',dict(result,lock=field,remote=pin,physical=sha(exp.OUT/'lock.json'),
                                   scores=sha(out/'scores.json'),scorer=sha(Path(__file__))))
    print('seal',sha(out/'summary.json'),flush=True)
