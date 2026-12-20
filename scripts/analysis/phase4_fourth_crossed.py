"""Isolated 4th closure transfer at fixed grasp. No camera, controller or live simulation connection."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_post_section as parent
import phase4_post_relief as relief
from phase4_post_section import (ROOT,DATA,HOME,read,sha,emit,check,dual,study,material,run,POST,CONTROL,lock)
from phase4_reserve_crossed import earlier,lab

ID = 'phase4_fourth_crossed_v1'
OUT = DATA/ID
PIN = '34ca2660fb1c11207cf40ae8060cb26aded23f08d18834d153e84724411966a3'
REST = relief.REST
PRE = (0,1,16,17,32,33,36,51)
AFTER = (104,105)
EXPECTED = [[24*j+11,24*j+11+k] for j in range(9) for k in (1,25)]
INITIAL = EXPECTED[:14]


def cases():
    keys = (CONTROL,*parent.deeper.GROUPS,run.ID,study.ID)
    return {g:list(parent.schedule()[g]) for g in keys}


def adapter():
    with patch.object(lab,'LUA',relief.ThirdReturn):
        return earlier.adapter()


def grade_source(g,n):
    p = DATA/g
    folder = 'resume' if g==CONTROL else 'recovery'
    r = read(p/folder/'summary.json')
    check(sha(p/folder/'summary.json')==sha(HOME/g/folder/'summary.json') and
          r['scores']==sha(p/folder/'scores.json')==sha(HOME/g/folder/'scores.json')
          and r['physical']==sha(p/'lock.json')==sha(HOME/g/'lock.json'),'unbound history')
    x = read(p/folder/'scores.json')[n]
    events = x['damage']['events']
    check(len(events) in (3,4) and all(v['passed'] and v['exact'] for v in events)
          and events[2]['edges']['newly_dead_edges']==14,'unverified original third closure')
    return x['verified'] and len(events)==4 and x['released'] and x['withdrawn']


def cutter(g,n,model):
    p = DATA/g
    files = read(p/'lock.json')
    d,r = [read(dual.evidence(p/n,files,k+'.json')) for k in ('run','result')]
    a = d['fourth_arrival']
    j = d[POST]['steps']
    event = r['tissue']['cut_events'][3]
    check(a['stamp']==event['t'] and event['from_angle']==.5 and event['to_angle']==0
          and event['constraints']==4 and a['q']==d['cycles']['3']['actions'][4]['before']['psm2']['q']
          and r['monitor'][a['steps']-1]['closures']==3 and r['monitor'][a['steps']]['closures']==4
          and [d[k]['steps']-j for k in (POST,'third_park',*run.bridge.chain.tags(3))]==[*PRE,*AFTER],
          'different donor stroke')
    pose = model.pose(np.asarray(a['q']))
    tip = pose[:,3]
    blade = [(pose[:,:3]@p+tip,pose[:,:3]@v) for p,v in model.blade_local()]
    return dict(step=REST+PRE[-1]+1,positions=[tip.tolist(),*[p.tolist() for p,v in blade]],
                axes=[v.tolist() for p,v in blade])


def plan():
    p = parent.OUT
    check(sha(p/'summary.json')==PIN==sha(HOME/parent.ID/'summary.json')
          and read(p/'summary.json')['scores']==sha(p/'scores.json')==sha(HOME/parent.ID/'scores.json')
          and read(p/'summary.json')['lock']==sha(p/'lock.json') and read(p/'lock.json')==lock(p)
          and read(p/'start.json')==parent.plan(),'unverified third returns')
    model = run.first.reach.constants()[0]
    donors = {g+'/'+n:cutter(g,n,model) for g,seq in cases().items() for n in seq if grade_source(g,n)}
    check(len(donors)==5 and len(cases()[CONTROL])==4 and sum(map(len,cases().values()))==12,
          'different control set')
    files = [Path(__file__),relief.ADAPTER,*(Path(v.__file__) for v in
             (parent,earlier,relief,lab,lab.policy,lab.specimen,run.first.reach,material))]
    return dict(id=ID,parent=PIN,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        cases=cases(),donors=donors,pre=list(PRE),after=list(AFTER),solver=lab.PHYSICS,
        adapter=sha256(adapter().encode()).hexdigest(),authority=False,qualification=False,independent_trials=0,
        design='Restore each observed third closure and replay all 45 closed return ticks. First reproduce '
        'every verified completed donor through fourth park, requiring per-step node, active contact, '
        'retention and slip identity. Hold both jaws at each recipient pose. Cross all five originally '
        'executed fourth blade poses with all twelve recorded returns. Measure the eight pre-closure '
        'support readings, contact alarms and exact 18 severed links separately. Post-separation widths '
        'are reported separately from pre-closure checks. An isolated native cut is not a motion plan, '
        'image decision, path clearance, release, or evidence of autonomous completion.')


def simulate(w,t,j,blade,control):
    damage,trace = [],[]
    raw = lab.execute
    def capture(runtime,script):
        header,*lines = raw(runtime,script)
        damage.extend(map(int,header.split()))
        return lines
    steps = REST+AFTER[-1]
    commands = np.broadcast_to(w.start,(steps,2,3,4)).copy()
    count = steps if control else REST
    check(j-t==REST and np.array_equal(commands[:count],w.tcp[t:t+count]),'changed reference grip')
    code = w.code+'local cutter='+lab.simtools.lua(blade)+'\n'
    error = 0.
    before = sha256()
    loader_text = adapter()
    with (patch.object(lab,'execute',capture),patch.object(lab,'LUA') as loader,patch.object(w,'code',code)):
        loader.read_text.return_value = loader_text
        for item,x in w.simulate(commands):
            k = item['step']
            if k<=count:
                idx = t+k-1
                ref = w.record['monitor'][idx]
                error = max(error,float(1000.*np.linalg.norm(x-w.x[idx],axis=2).max()))
                check(error<1.e-6 and not item['alarms'] and all(
                    sorted(item[a]['active'])==sorted(c['node'] for c in ref['contacts'][a])
                    and item[a]['retained']==sorted(ref['health'][a]['retained'])
                    and abs(item[a]['drift_mm']-ref['health'][a]['drift_mm'])<1.e-6
                    for a in lab.ARMS),'changed donor or third return')
            if k<REST:
                continue
            i = k-REST
            if i<=PRE[-1]:
                before.update(x.tobytes())
            trace.append(dict(step=i,alarms=item['alarms'],slip=[item[a]['drift_mm'] for a in lab.ARMS],
                deep=[item[a]['deep'] for a in lab.ARMS],kept=[len(item[a]['retained']) for a in lab.ARMS],
                spans=material.spans(w.x[143],x) if i in PRE+AFTER else None))
    fired = trace[-1]['step']>PRE[-1]
    edges = sorted([damage[i:i+2] for i in range(1,len(damage),2)]) if fired else []
    check(not control or (len(trace)==106 and damage[0]==4 and edges==EXPECTED),'different donor outcome')
    return dict(control=control,verified_ticks=count,error_mm=error,prefix=before.hexdigest(),trace=trace,
                direct=damage[0] if fired else None,dead=edges)


def replay(args):
    key,source,blade = args
    g,n = key.split('/')
    w,t,j = relief.restore(g,n,lab.LuaRuntime())
    check(j==parent.schedule()[g][n][POST],'different starting state')
    origin = sha256(w.x[j-2:j].tobytes()+w.start.tobytes()).hexdigest()
    return key,source,origin,simulate(w,t,j,blade,source==key)


def predict(cfg,check_only=False):
    if not check_only:
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',cfg)
    records = {g+'/'+n:dict(probes={}) for g,group in cfg['cases'].items() for n in group}
    with ProcessPoolExecutor(max_workers=5) as workers:
        for own in (True,False):
            probes = [(k,q,v) for k in records for q,v in cfg['donors'].items() if (k==q)==own]
            for key,source,origin,trial in workers.map(replay,probes):
                r = records[key]
                check(r.setdefault('origin',origin)==origin,'changed history')
                r['probes'][source] = trial
                print('reference' if own else 'crossed',key,source,flush=True)
            if check_only:
                return
    check(cfg==plan(),'inputs changed')
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def validate_widths(spans):
    check(list(spans)==list(material.STATIONS),'missing width')
    for v in spans.values():
        check(np.isfinite([v['mm'],v['mad']]).all() and v['mad']>=0. and
              v['action']==('dispersion' if v['mad']>.15 else 'would_pull' if v['mm']>.12 else
                            'overstretch_veto' if v['mm']<-.12 else 'in_band'),'different width check')
    return all(v['action']=='in_band' for v in spans.values())


def grade(trial,own):
    seq = trial['trace']
    last = seq[-1]
    check(trial['control']==own and trial['verified_ticks']==REST+(AFTER[-1] if own else 0)
          and 0.<=trial['error_mm']<1.e-6 and 0<=last['step']<=AFTER[-1]
          and [v['step'] for v in seq]==list(range(last['step']+1))
          and not any(v['alarms'] for v in seq[:-1]) and (last['step']==AFTER[-1] or last['alarms']),
          'lost check')
    widths = {}
    for r in seq:
        check(len(r['slip'])==len(r['deep'])==len(r['kept'])==2 and np.isfinite(r['slip']).all()
              and (r['alarms'] or min(r['deep'])>=2 and min(r['kept'])>=3 and max(r['slip'])<.15)
              and (r['spans'] is not None)==(r['step'] in PRE+AFTER),'missing safety check')
        if r['spans'] is not None:
            widths[str(r['step'])] = r['spans']
            validate_widths(r['spans'])
    fired = last['step']>PRE[-1]
    check((fired and trial['direct'] is not None and set(map(tuple,INITIAL))<=set(map(tuple,trial['dead']))
           and len(trial['dead'])==14+trial['direct']) or
          (not fired and trial['direct'] is None and not trial['dead']),'unexpected native sweep')
    return dict(control=own,verified_ticks=trial['verified_ticks'],error_mm=trial['error_mm'],
        prefix=trial['prefix'],last=last['step'],alarms=last['alarms'],frames=widths,
        direct=trial['direct'],dead=trial['dead'],peak_slip=[max(x['slip'][i] for x in seq) for i in range(2)],
        min_deep=[min(x['deep'][i] for x in seq) for i in range(2)],
        min_kept=[min(x['kept'][i] for x in seq) for i in range(2)])


def assess(value,own):
    end = value['last']
    check(value['control']==own and value['verified_ticks']==REST+(AFTER[-1] if own else 0)
          and 0.<=value['error_mm']<1.e-6 and 0<=end<=AFTER[-1]
          and list(value['frames'])==[str(k) for k in PRE+AFTER if k<=end],'wrong frame sequence')
    passed = {int(k):validate_widths(q) for k,q in value['frames'].items()}
    contact = not value['alarms']
    check(not contact or (end==AFTER[-1] and min(value['min_kept'])>=3 and min(value['min_deep'])>=2
          and max(value['peak_slip'])<.15),'invalid support')
    pre = all(passed.get(k,False) for k in PRE)
    exact = end>PRE[-1] and value['direct']==4 and value['dead']==EXPECTED
    check(not own or exact and contact,'reference mismatch')
    return dict(pre=pre,contact=contact,exact=exact,joint=pre and contact and exact,
                after=all(passed.get(k,False) for k in AFTER))


def summarize(rows,cfg):
    check(cfg['cases']==cases() and list(rows)==[g+'/'+n for g,v in cases().items() for n in v]
          and len(cfg['donors'])==5 and set(cfg['donors'])<=set(rows),'different crossing')
    agg = {}
    for k,r in rows.items():
        probes = r['probes']
        check(set(probes)==set(cfg['donors']) and len({v['prefix'] for v in probes.values()})==1 and
              all([v['frames'].get(str(i)) for i in PRE]==
                  [next(iter(probes.values()))['frames'].get(str(i)) for i in PRE] for v in probes.values()),
              'different pre-cut state')
        agg[k] = {key:assess(x,k==key) for key,x in probes.items()}
    result = {}
    for name,groups in (('ordinary',(CONTROL,)),('nominal',parent.deeper.GROUPS),('symmetric',(run.ID,)),
                        ('reserved',(study.ID,)),('all',cfg['cases'])):
        keys = [k for k in rows if k.split('/')[0] in groups]
        batch = [v for k in keys for v in agg[k].values()]
        result[name] = dict(n=len(keys),origins=len({rows[k]['origin'] for k in keys}),
            pre=sum(next(iter(agg[k].values()))['pre'] for k in keys),crosses=len(batch),
            contact=sum(x['contact'] for x in batch),exact=sum(x['exact'] for x in batch),
            joint=sum(x['joint'] for x in batch),after=sum(x['after'] for x in batch),
            all_five=sum(all(v['joint'] for v in agg[k].values()) for k in keys))
    return dict(groups=result,controls=len(cfg['donors']),independent_trials=0,authority=False,qualification=False)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unverified replay')
    rows = {}
    for k,v in read(OUT/'predictions.json').items():
        rows[k] = dict(origin=v['origin'],probes={q:grade(z,k==q) for q,z in v['probes'].items()})
    report = summarize(rows,cfg)
    check(plan()==cfg and lock(OUT)==read(OUT/'lock.json'),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--controls']:
        predict(cfg,True)
    elif sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --score and prediction seal')
        score(cfg,sys.argv[2])
