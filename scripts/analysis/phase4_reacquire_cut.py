"""Cross parked estimates and the historical cutter with matched nominal and recovered supports."""
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np

import phase4_reacquire_physics as grade
from phase4_reacquire_audit import (trial,source,read,sha,emit,lock,check,ROOT,HOME,DATA,SLOTS,
                                    TICKS,MODES,plan as observation_plan,OUT as IN)
from phase4_uneven_response_audit import lab,ref,EXPECTED,DELAY
from phase4_reserve_crossed import earlier,material

ID = 'phase4_reacquire_cut_v1'
OUT = DATA/ID
METHODS = ('recorded',*MODES)
WINDOWS = {'control':(354,355,*ref.TIMES),'recovered':ref.GATES}


def plan(pin):
    cfg = read(IN/'start.json')
    check(pin==sha(IN/'lock.json') and lock(IN)==read(IN/'lock.json') and cfg==observation_plan(cfg['physical'])
          and TICKS==ref.GATES[:6] and DELAY==129,'unbound optical predictions')
    paths = [Path(__file__),lab.LUA,*(Path(m.__file__) for m in (grade,lab,ref,earlier,material,lab.policy))]
    return dict(id=ID,physical=cfg['physical'],optical=pin,cases=cfg['cases'],methods=list(METHODS),
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                windows={k:list(v) for k,v in WINDOWS.items()},expected=EXPECTED,authority=False,
                qualification=False,independent_trials=0,
                design='Cross only the first pair of closed parked observations with the historical third '
                'blade. Compare the corresponding unstressed scene and the measured recovery separately. '
                'Freeze cutter inputs before loading recorded material. All matched prefixes through 353, '
                'the nominal reference through 458, other nominal cuts through 405 and every recovery '
                'through 516 must reconstruct with less than 1e-6 mm error. After 516 hold the last '
                'measured support, close after 534 and inspect through 587. Preserve all optical refusals. '
                'Test four new links and the entire dead set, ten three-span gates and native contacts. '
                'Report vetoes separately. A closed-snapshot cut cannot establish safe execution.')


def freeze(cfg):
    observations = read(IN/'predictions.json')
    rows = {}
    for n,g in cfg['cases'].items():
        d = read(ref.evidence(g,n,'run.json'))
        q = d['third_arrival']['q']
        check(q==d['cycles']['2']['actions'][4]['before']['psm2']['q'],'changed original pose')
        raw = observations[n]
        conditions = rows[n] = {}
        for key,ticks in WINDOWS.items():
            pair = raw['control'] if key=='control' else next(iter(raw['observed']),None)
            if pair is None:
                conditions[key] = None
                continue
            grade.validate(pair,ticks[:2])
            geom = pair['geometry']
            poses = {m:(q if m=='recorded' else geom['plans'].get(m,{}).get('end_q')) for m in METHODS}
            conditions[key] = dict(poses=poses,ticks=list(ticks[:2]),digests=geom['images'],
                                   normal=pair['normal'],refusals=geom['refusals'],authority=False)
    return rows


def predict(pin):
    cfg = plan(pin)
    rows = freeze(cfg)
    check(not OUT.exists() and cfg==plan(pin),'changed inputs or previous prediction')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def blade(q,model,delay):
    check(np.shape(q)==(6,) and np.isfinite(q).all() and delay in (0,DELAY),'invalid cutter')
    pose = model.pose(np.asarray(q))
    tip = pose[:,3]
    joints = [(pose[:,:3]@p+tip,pose[:,:3]@a) for p,a in model.blade_local()]
    return 'local cutter='+lab.simtools.lua(dict(step=405-lab.INDEX+delay,
        positions=[tip.tolist(),*[p.tolist() for p,a in joints]],axes=[a.tolist() for p,a in joints]))+'\n'


def paths(w,control):
    check(len(w.x)==len(w.tcp)==516 and np.array_equal(w.x[:353],control.x[:353])
          and np.array_equal(w.tcp[:353],control.tcp[:353]) and np.array_equal(w.u,control.u)
          and np.array_equal(w.v,control.v) and w.record['monitor'][:353]==control.record['monitor'][:353],
          'unmatched initial state')
    return dict(control=control.tcp[353:458],
                recovered=np.concatenate((w.tcp[353:],np.repeat(w.tcp[-1:],587-516,axis=0))))


def simulate(w,key,path,code,method):
    ticks = WINDOWS[key]
    limit = (458 if method=='recorded' else 405) if key=='control' else 516
    check(len(path)==ticks[-1]-353 and np.array_equal(path[:limit-353],w.tcp[353:limit]),
          'different recorded path')
    execute = lab.execute
    damage,frames = [],{}
    def capture(runtime,script):
        header,*lines = execute(runtime,script)
        damage.extend(map(int,header.split()))
        return lines
    err,slip,deep,kept = 0.,0.,np.inf,np.inf
    adapter = earlier.adapter()
    with (patch.object(lab,'execute',capture),patch.object(lab,'LUA') as loader,
          patch.object(w,'code',w.code+code)):
        loader.read_text.return_value = adapter
        for t,(item,x) in enumerate(w.simulate(path),354):
            check(t==353+item['step'],'skipped step')
            if t<=limit:
                expected = w.record['monitor'][t-1]
                err = max(err,float(1000.*np.linalg.norm(x-w.x[t-1],axis=2).max()))
                check(err<1.e-6 and not item['alarms'] and all(
                    sorted(item[a]['active'])==sorted(c['node'] for c in expected['contacts'][a])
                    and item[a]['retained']==sorted(expected['health'][a]['retained'])
                    and abs(item[a]['drift_mm']-expected['health'][a]['drift_mm'])<1.e-6
                    for a in lab.ARMS),'unmatched recorded dynamics')
            if t in ticks:
                frames[str(t)] = material.spans(w.x[143],x)
            slip = max(slip,*(item[a]['drift_mm'] for a in lab.ARMS))
            deep = min(deep,*(item[a]['deep'] for a in lab.ARMS))
            kept = min(kept,*(len(item[a]['retained']) for a in lab.ARMS))
    check(t>=limit and (t==ticks[-1] or item['alarms']) and
          list(frames)==[str(k) for k in ticks if k<=t],'incomplete replay')
    fired = t>ticks[-3]
    dead = sorted([damage[i:i+2] for i in range(1,len(damage),2)]) if fired else []
    check(not fired or (len(damage)%2==1 and len(dead)==len({tuple(v) for v in dead})),'bad damage')
    return dict(frames=frames,limit=limit,error_mm=err,end=t,alarms=item['alarms'],dead=dead,
                direct=damage[0] if fired else None,max_slip_mm=slip,min_deep=deep,min_kept=kept)


def criterion(key,method,v):
    ticks = WINDOWS[key]
    end,frames = v['end'],v['frames']
    limit = (458 if method=='recorded' else 405) if key=='control' else 516
    check(v['limit']==limit<=end<=ticks[-1] and 0.<=v['error_mm']<1.e-6
          and list(frames)==[str(k) for k in ticks if k<=end]
          and (v['alarms'] or end==ticks[-1] and v['max_slip_mm']<.15
               and v['min_deep']>=2 and v['min_kept']>=3),'invalid mechanical record')
    exact = v['direct']==4 and v['dead']==EXPECTED
    before = earlier.normal(frames,ticks[:-2])
    after = earlier.normal(frames,ticks[-2:])
    if key=='control' and method=='recorded':
        check(exact and not v['alarms'],'historical closure not reproduced')
    return dict(exact=exact,before=before,after=after,joint=bool(exact and before and after and not v['alarms']))


def verified(cfg):
    q = HOME/trial.ID
    report = read(q/'audit/summary.json')
    rows = read(q/'audit/scores.json')
    check(cfg['physical']==sha(q/'lock.json') and cfg['optical']==report['lock']==sha(q/'audit/lock.json')
          and report['scores']==sha(IN/'scores.json')==sha(q/'audit/scores.json')
          and sha(q/'audit/summary.json')==sha(IN/'summary.json') and report['scorer']==sha(Path(grade.__file__))
          and {n:r['observation'] for n,r in rows.items()}==read(IN/'predictions.json') and
          report==dict(grade.summarize(rows,read(IN/'start.json')),lock=cfg['optical'],
                       scores=report['scores'],scorer=report['scorer']),'unverified acquisition')
    return rows


def replay(cfg,frozen,evidence):
    runtime = lab.LuaRuntime()
    model = source.run.first.reach.constants()[0]
    rows = {}
    for n,g in cfg['cases'].items():
        row = rows[n] = dict(verified=evidence[n]['verified'],input=frozen[n],profiles={})
        if not row['verified']:
            continue
        w = lab.Replay(trial.ID+'/'+n,runtime)
        control = lab.Replay(g+'/'+n,runtime)
        row['origin'] = ref.initial(control,n)
        for key,path in paths(w,control).items():
            record = w if key=='recovered' else control
            delay = DELAY if key=='recovered' else 0
            values = row['profiles'][key] = {}
            for m,q in frozen[n][key]['poses'].items():
                if q is None:
                    values[m] = None
                    continue
                code = blade(q,model,delay)
                if m=='recorded':
                    check(code==ref.blade(control,g,n,model,delay),'different cutter adapter')
                v = simulate(record,key,path,code,m)
                values[m] = dict(raw=v,grade=criterion(key,m,v))
                print(n,key,m,v['direct'],values[m]['grade'],flush=True)
    return rows


def summarize(rows,cfg):
    check(list(rows)==list(cfg['cases'])==list(SLOTS) and cfg['methods']==list(METHODS)
          and cfg['expected']==EXPECTED and cfg['windows']=={k:list(v) for k,v in WINDOWS.items()}
          and not cfg['authority'] and not cfg['qualification'],'wrong comparison')
    ok = [r for r in rows.values() if r['verified']]
    stats = {}
    errors = []
    for key,ticks in WINDOWS.items():
        totals = stats[key] = {}
        for m in METHODS:
            count = totals[m] = dict(cases=len(rows),tested=0,exact=0,extra=0,missing=0,alarm=0,
                                     before=0,after=0,joint=0,first_support=0,joint_with_first_support=0)
            for r in ok:
                req = r['input'][key]
                profiles = r['profiles'][key]
                item = profiles[m]
                check(not req['authority'] and req['ticks']==list(ticks[:2]) and
                      len(set(req['digests']))==2 and list(profiles)==list(req['poses'])==list(METHODS)
                      and (item is None)==(req['poses'][m] is None),'wrong comparison inputs')
                if item is None:
                    check(m!='recorded' and (m in req['refusals'] or 'approach' in req['refusals']),
                          'unexplained exclusion')
                    continue
                raw,status = item['raw'],item['grade']
                check(status==criterion(key,m,raw),'changed score')
                errors.append(raw['error_mm'])
                count['tested'] += 1
                count['extra'] += int(any(x not in EXPECTED for x in raw['dead']))
                count['missing'] += int(any(x not in raw['dead'] for x in EXPECTED))
                count['alarm'] += int(bool(raw['alarms']))
                count['first_support'] += int(req['normal'])
                count['joint_with_first_support'] += int(status['joint'] and req['normal'])
                for k,v in status.items():
                    count[k] += int(v)
    return dict(cases=len(rows),verified=len(ok),profiles=len(errors),max_replay_mm=max(errors,default=None),
                results=stats,authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = read(OUT/'start.json')
    inputs = read(OUT/'predictions.json')
    def verify():
        check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and cfg==plan(cfg['optical'])
              and inputs==freeze(cfg) and not (OUT/'scores.json').exists(),'wrong seal or repeated grading')
        return verified(cfg)
    evidence = verify()
    rows = replay(cfg,inputs,evidence)
    summary = summarize(rows,cfg)
    check(verify()==evidence,'changed physical evidence')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json'),audit=sha(IN/'summary.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply a sealed input')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
