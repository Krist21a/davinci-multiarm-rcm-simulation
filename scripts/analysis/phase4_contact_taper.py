"""Does deceleration near peak improve native grasp at the protected two-step cadence?"""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_contact_cadence as cadence
from phase4_contact_cadence import prior,lab,HOME,DATA,read,sha,emit,check,SLOTS,lock

ID = 'phase4_contact_taper_v1'
OUT = DATA/ID
PIN = '91d2eb9aff539d98cfdb729d21a5ce1391448608c9af1319101da9cbe6f69d2c'
PROFILES = {'flat':[2]*6,'two_levels':[4,4,1,1,1,1],
            'three_levels':[4,2,2,2,1,1],'paired':[3,3,2,2,1,1]}
ORDER = {**PROFILES,**{k+'_reverse':v[::-1] for k,v in PROFILES.items() if k!='flat'}}


def travel(mode):
    check(mode in ORDER,'unknown taper')
    sequence = ORDER[mode]+[0,0]+[-2]*6
    check(len(sequence)==14 and sum(sequence)==0 and min(sequence[:6])>0 and max(sequence)<=4,
          'changed protected schedule')
    grid = np.zeros((30,2))
    grid[1:29,0] = np.repeat(np.cumsum(sequence),2)/80.
    return grid


def control():
    q = HOME/cadence.ID
    s = read(q/'summary.json')
    rows = read(q/'scores.json')
    check(sha(q/'summary.json')==PIN and s['scores']==sha(q/'scores.json')
          and s['lock']==sha(q/'lock.json') and read(q/'lock.json')['start']==sha(q/'start.json')
          and read(q/'start.json')==cadence.plan() and s==dict(cadence.summarize(rows),
              lock=s['lock'],scores=s['scores']),'changed constant-step reference')
    return rows


def plan():
    return dict(id=ID,parent=PIN,code=sha(Path(__file__)),slots=list(control()),order=ORDER,
        design='Exploratory after two 0.025 mm losses. Repeat constant control exactly and '
            'exchange order of the same six positive increments. Use 0.0125 mm units. '
            'Original two ticks per command, hold from 366 through 370 then return six '
            'times 0.025 mm by 382 and observe 383. No new material, motion budget, '
            'control signals or tuning. Censor on original first alarm. A decreasing profile '
            'may be proposed for paired testing only if all four slots keep every originally '
            'active left point all the way through return, no alarm, and fewer than four '
            'complete with either flat or reverse control. Count duplicates. If several '
            'qualify prefer lowest peak step and then smallest sum of squared increments. '
            'No inverse kinematics, live control, autonomous recovery or qualification.')


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    runtime = lab.LuaRuntime()
    results = {}
    for name in SLOTS:
        world = lab.Replay(prior.PARENT+'/'+name,runtime)
        results[name] = {}
        for mode in ORDER:
            grid = travel(mode)
            poses = np.repeat(world.start[None],len(grid),axis=0)
            poses[:,:,:,3] += grid[:,:,None]*.001*np.array([-1.,1.])[None,:,None]*world.u
            records = [dict(x,mm=grid[x['step']-1].tolist()) for x,_ in world.simulate(poses)]
            results[name][mode] = records
        print(name,flush=True)
    check(plan()==spec,'changed inputs')
    emit(OUT/'traces.json',results)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    orig = control()
    check(list(rows)==SLOTS and all(list(d)==list(ORDER) and d['flat']==orig[k]['profiles']['half']
          for k,d in rows.items()),'changed native control')
    report = {}
    for mode in ORDER:
        grid = travel(mode)
        cases = [d[mode] for d in rows.values()]
        for x in cases:
            n = x['steps']
            check(1<=n<=30 and x['last_mm']==grid[n-1].tolist() and
                  (x['alarms'] or (n==30 and min(x['minimum'])>=2 and max(x['maximum'])<.15)),
                  'unverified return')
        report[mode] = dict(returned=sum(not x['alarms'] for x in cases),
            intact=sum(not x['alarms'] and not x['lost'][0] for x in cases),
            first_alarm=[353+x['steps'] if x['alarms'] else None for x in cases],
            minimum_left=min(x['minimum'][0] for x in cases))
    candidates = [k for k in PROFILES if k!='flat' and report[k]['intact']==4
                  and max(report['flat']['returned'],report[k+'_reverse']['returned'])<4]
    candidates.sort(key=lambda k:(max(ORDER[k]),sum(x*x for x in ORDER[k])))
    return dict(profiles=report,candidates=candidates,selected=next(iter(candidates),None),
                distinct=len({x['history'] for x in cadence.parent().values()}),
                qualification=False,authority=False,new_trajectories=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json') and
          read(OUT/'start.json')==plan(),'unsealed inputs')
    data = read(OUT/'traces.json')
    with patch.object(cadence,'travel',travel):
        rows = {k:{m:cadence.measure(z,m) for m,z in v.items()} for k,v in data.items()}
    summary = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected replay receipt')
        score(sys.argv[2])
