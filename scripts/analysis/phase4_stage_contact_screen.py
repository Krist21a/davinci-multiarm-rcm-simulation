"""Screen pre-third-stage support perturbations with the native two-cut mechanics only."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

import phase4_third_challenge as old
from phase4_third_challenge import HOME,DATA,ROOT,ARMS,STATIONS,read,sha,emit,check,lab,spans
from phase4_stationary_balance import ID as STUDY,LIVE,SLOTS

ID = 'phase4_stage_contact_screen_v1'
OUT = DATA/ID
CONTROL = 'phase4_visual_resume_v16'
PARENTS = {CONTROL:('resume',old.GROUPS[CONTROL][1]),
           LIVE:('recovery','d2222fb6865e0a858f151c46c54bd05a917730a11a9ffbbc635cab5d2fa5565b')}
BALANCE = 'f8bfc58c594b865934efaede57aa0537f2f320b56d1a11a6971a661c5ebdba48'
DIRECTIONS = dict(old.DIRECTIONS,translate_right=[1,1],translate_left=[-1,-1])
N = old.N


def plan():
    path = HOME/STUDY
    check(sha(path/'summary.json')==BALANCE and read(path/'summary.json')['scores']==sha(path/'scores.json')
          and read(path/'summary.json')['history']['moving_despite_quiet']==1 and lab.INDEX==352 and N==12,
          'changed context')
    cases = {}
    for name,(stage,pin) in PARENTS.items():
        f = HOME/name/stage
        s = read(f/'summary.json')
        check(sha(f/'summary.json')==pin and sha(f/'scores.json')==s['scores']
              and sha(f.parent/'lock.json')==s['physical']==sha(DATA/name/'lock.json'),'unverified comparison')
        rows = read(f/'scores.json')
        check(list(rows)==list(SLOTS),'incomplete group')
        for k,v in rows.items():
            if name==LIVE and not v['recovery']['restarted']:
                check('third_stage' not in v['hold'],'unreported approach')
                continue
            check(v['hold']['third_confirm']['functional'] and
                  ((name==CONTROL and v['verified'] and v['hold']['third_stage']['functional']) or
                   (name==LIVE and v['error']=='support refused at third_stage' and v['closures']==2)),
                  'invalid terminal support')
            cases[name+'/'+k] = 390 if name==CONTROL else 515
    check(len(cases)==6,'different exposure count')
    files = [Path(__file__),Path(old.__file__),ROOT/'scripts/analysis/phase4_stationary_balance.py']
    return dict(id=ID,parents={k:v[1] for k,v in PARENTS.items()},balance=BALANCE,cases=cases,
         inputs={**old.previous.plan()['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
         directions=DIRECTIONS,ticks=N,offset_mm=.15,
         design='Isolated contact replay. Start at second park, reproduce the recorded support path '
         'through the closed third-stage exposure before touching the final twelve poses. Use all four '
         'V16 passes and both registered V2 restarts. Never continue after a refused observation. '
         'Match untreated control nodes and drift within 1e-6 mm and all active and retained identities. '
         'Then move either side, both sides, or translate both in the same world direction, in six '
         '0.025 mm increments held two ticks each. No camera synthesis, actuator, collision or IK claim. '
         'Stop recording at the first native contact, deep grip, slip or tear alarm. Compare the loaded '
         'left, right and full material spans and full change vs second park. Require all six histories '
         'alarm-free, all unchanged controls normal and all six intended full-width labels before '
         'nominating a directional calibration. Separately report any whole-width-quiet shifted pair. '
         'Identify repeated starts. No intervention, new cut or qualification.')


def schedule(w,end,mode):
    start = end-N
    check(mode in DIRECTIONS and w.tcp.shape[1:]==(2,3,4) and 353<start<end<=len(w.tcp)
          and abs(np.linalg.norm(w.u)-1.)<1.e-7,'invalid exposure schedule')
    poses = w.tcp[353:end].copy()
    a = w.tcp[start-1]
    check(np.array_equal(poses[-N:],np.repeat(a[None],N,axis=0)) and (a[1,:,3]-a[0,:,3])@w.u>0.,
          'unexpected support motion')
    if mode!='hold':
        grid = np.repeat(np.arange(1,7),2)*.000025
        poses[-N:,:,:,3] += grid[:,None,None]*np.outer(DIRECTIONS[mode],w.u)
    return poses


def reference(key,tick,runtime):
    name,slot = key.split('/')
    f = DATA/key/'run.json'
    check(sha(f)==read(HOME/name/'lock.json')[slot+'/run.json'],'changed recorded session')
    d = read(f)
    check(d['third_stage']['steps']==tick and d['third_confirm']['steps']==tick-15
          and d['third_confirm']['consumed'] and d['third_stage']['consumed']==(name==CONTROL)
          and d['second_park']['steps']==353 and d['third_stage']['jaws']==[0.,0.],
          'unregistered stage')
    w = lab.Replay(key,runtime)
    check(all(x['closures']==2 for x in w.record['monitor'][352:tick]),'different cut topology')
    return w


def simulate(w,end,mode):
    poses = schedule(w,end,mode)
    rows = []
    deviation = 0.
    for item,xyz in w.simulate(poses):
        tick = 353+item['step']
        if mode=='hold' or tick<=end-N:
            entry = w.record['monitor'][tick-1]
            deviation = max(deviation,float(1000.*np.linalg.norm(xyz-w.x[tick-1],axis=2).max()))
            for a in ARMS:
                check(sorted(item[a]['active'])==sorted(c['node'] for c in entry['contacts'][a])
                      and item[a]['retained']==sorted(entry['health'][a]['retained'])
                      and abs(item[a]['drift_mm']-entry['health'][a]['drift_mm'])<1.e-6
                      and not item['alarms'],'changed baseline contact')
        if tick>end-N:
            rows.append(dict(item,step=tick-(end-N),spans=spans(w.x[143],xyz),
                             change=spans(w.x[352],xyz)))
    check(deviation<1.e-6 and rows and (len(rows)==N or rows[-1]['alarms']),'unverified continuation')
    return dict(trace=rows,maximum_error_mm=deviation)


def lock():
    return {k:sha(OUT/(k+'.json')) for k in ('start','traces')}


def predict(pin):
    spec = plan()
    check(sha(OUT/'start.json')==pin and spec==read(OUT/'start.json')
          and not (OUT/'traces.json').exists(),'unregistered profiles')
    runtime = lab.LuaRuntime()
    worlds,records = {},{}
    for key,tick in spec['cases'].items():
        w = worlds[key] = reference(key,tick,runtime)
        ref = simulate(w,tick,'hold')
        i = tick-N
        origin = sha256(w.x[i-2:i].tobytes()+w.tcp[i-1].tobytes()).hexdigest()
        records[key] = dict(origin=origin,profiles=dict(hold=ref))
        print(key,ref['maximum_error_mm'],flush=True)
    for m in list(DIRECTIONS)[1:]:
        for k,w in worlds.items():
            records[k]['profiles'][m] = simulate(w,spec['cases'][k],m)
        print(m,flush=True)
    check(plan()==spec,'changed simulation')
    emit(OUT/'traces.json',records)
    emit(OUT/'lock.json',lock())
    print('seal',sha(OUT/'lock.json'),flush=True)


def classify(m,profile):
    t = old.measure(profile,m)
    v = profile['trace'][-1]['change']
    old.validate(v)
    return dict(t,change=v)


def summarize(rows,spec):
    check(list(rows)==list(spec['cases']) and spec['directions']==DIRECTIONS and
          all(list(x['profiles'])==list(DIRECTIONS) and len(x['origin'])==64 for x in rows.values()),
          'missing comparison')
    report = {}
    for m,command in DIRECTIONS.items():
        seq = [r['profiles'][m] for r in rows.values()]
        for x in seq:
            old.validate(x['change'])
            old.validate(x['spans'])
            check(0<=x['maximum_error_mm']<1.e-6 and 0<x['steps']==len(x['series'])<=N
                  and x['spans']==x['series'][-1] and (x['alarms'] or (x['steps']==N and min(x['min_kept'])>=3
                  and min(x['min_deep'])>=2 and max(x['max_drift_mm'])<.15)),'incomplete trace')
        ok = [x for x in seq if not x['alarms']]
        label = 'in_band' if command[0]==command[1] else old.label(m)
        matched = {k:sum(x['spans'][k]['action']==label for x in ok) for k in STATIONS}
        changed = sum(x['change']['full']['action']==label for x in ok)
        report[m] = dict(target=label,complete=len(ok),matched=matched,change=changed,
            all_normal=sum(all(t['action']=='in_band' for t in x['spans'].values()) and
                           x['change']['full']['action']=='in_band' for x in ok),
            alarms=[x['alarms'] for x in seq if x['alarms']])
    n = len(rows)
    check(report['hold']['complete']==n,'invalid baseline')
    return dict(cases=n,origins=len({v['origin'] for v in rows.values()}),comparisons=n*len(report),
        profiles=report,directional=[m for m,x in report.items() if x['target']!='in_band' and
        report['hold']['all_normal']==x['complete']==x['matched']['full']==x['change']==n],
        authority=False,synthetic_images=0,new_trials=0,qualification=False)


def score(pin):
    spec = plan()
    check(sha(OUT/'lock.json')==pin and lock()==read(OUT/'lock.json') and read(OUT/'start.json')==spec
          and not (OUT/'scores.json').exists(),'unsealed mechanical replay')
    traces = read(OUT/'traces.json')
    rows = {k:dict(origin=r['origin'],profiles={m:classify(m,v) for m,v in r['profiles'].items()})
            for k,r in traces.items()}
    report = summarize(rows,spec)
    check(read(OUT/'lock.json')==lock() and plan()==spec,'changed evidence')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--start',action='store_true')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    opt = parser.parse_args()
    if opt.start:
        spec = plan()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',spec)
        print('seal',sha(OUT/'start.json'),flush=True)
    elif opt.predict:
        predict(opt.predict)
    else:
        score(opt.score)
