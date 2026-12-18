"""Paired native dynamics of left reseats closer to the last visually verified approach."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import phase4_grasp_load_rate as rate
import phase4_preload_noise as noise
from phase4_grasp_load_rate import engine,angles,capture,ROOT,HOME,DATA,SLOTS,read,sha,check,emit,lock

ID = 'phase4_left_visibility_dynamics_v1'
OUT = DATA/ID
SOURCE = HOME/rate.ID
PINS = ('bafa5fe59e6441b3ab5e8dacaa95cb3967805c5cebcbe3974be0fb1060aa7408',
        '8da0139c376bd381f2ff626c4f2b4cbcc4d0d9e1a4aa37c60eda72d694487e76')
LEFT = [(3.2,1.4),(3.4,1.425),(3.6,1.45),(3.8,1.475),(4.,1.5)]
CASES = [(i,mode) for i in range(5) for mode in ('right','both')]
LOAD = 'right'
RATE = 'pulse'


def plan():
    files = [Path(__file__),Path(rate.__file__),Path(noise.__file__)]
    sources = {}
    for module,pin in zip((rate,noise),PINS,strict=True):
        folder = HOME/module.ID
        summary = read(folder/'summary.json')
        old = read(folder/'start.json')
        check(sha(folder/'summary.json')==pin and old==module.plan()
              and sha(folder/'scores.json')==summary['scores'] and sha(folder/'lock.json')==summary['lock'],
              'changed prior study')
        sources.update(old['sources'])
        files.extend(folder/(k+'.json') for k in ('start','lock','scores','summary'))
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(np.allclose(LEFT,np.linspace(LEFT[0],LEFT[-1],5)) and list(rate.LOADS[LOAD])==[.20,.25]
          and rate.POSITION==[2.6,2.9125],'changed paired design')
    return dict(id=ID,sources=sources,settings=[list(p) for p in LEFT],order=[list(x) for x in CASES],
        slots=list(SLOTS),load=LOAD,rate=RATE,parents=list(PINS),
        design='Five equally spaced left jaw reseats on the straight segment from the earlier V16 '
               'grasp to the verified differential preload. Keep the same right position, .00525 '
               'closure and .25 mm preload with .20 on the left. Compare original .00975 and tighter '
               '.00725 left closure only on reseat. Replay all four open captures with original '
               'contact, strain, three-deep left preload, transfer and slip vetoes through prescribed '
               'breaks on ticks 196/300 and five 0.30 mm inward waypoints starting after tick 353, '
               'same 0.05 mm per pair and six stationary steps. Require four matching archived '
               'terminal controls. Rank settings passing all four by closeness to earlier optical pose '
               'then unchanged left closure. Optical visibility, actual mesh motion, release, RCM, '
               'cuts and recovery require separate checks. No new eligibility or qualification.')


def path(world,index):
    check(type(index) is int and 0<=index<len(LEFT),'invalid left index')
    poses = rate.path(world,LOAD,RATE)
    depth,shift = np.array(LEFT[index])-LEFT[-1]
    delta = .001*(depth*world.u+shift*world.v)
    # Replay begins at the third recorded step. Open left on 19-20, move on 21-22 and 23-24.
    check(engine.START==2 and engine.PRE==30,'changed admission')
    poses[18:20,0,:,3] += .5*delta
    poses[20:,0,:,3] += delta
    origin,mid,goal = poses[[17,19,21],0,:,3]
    check(np.linalg.norm(goal-origin)<=.0007+1.e-10 and np.linalg.norm(mid-(goal+origin)/2.)<1.e-5
          and np.all(poses[20:30,0]==poses[20,0]),'unregistered reseat')
    return poses


def trial(job):
    slot,index,mode = job
    world = engine.OpenReplay(capture.OUT/slot)
    vertices,stats = angles.calibrate(capture.OUT/slot)
    angles.adjust(world,mode,vertices)
    poses = path(world,index)
    world.path = lambda position,schedule:poses
    result = engine.simulate(world,rate.POSITION,RATE)
    if result['last_tick']>=128:
        state = result['history'][127]['health']
        bad = [a+':transport' for j,a in enumerate(engine.ARMS)
               if state[a].get('moved_mm',0.)<.8*rate.LOADS[LOAD][j]]
        if bad and (result['last_tick']>128 or not result['alarms']):
            result.update(last_tick=128,alarms=bad,history=result['history'][:128])
    return dict(left=list(LEFT[index]),mode=mode,record=result,geometry=stats)


def predict():
    info = plan()
    pins = read(HOME/capture.ID/'lock.json')
    check(capture.seal()==pins,'unsealed jaws')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    jobs = [(s,i,m) for i,m in CASES for s in SLOTS]
    data = {s:[] for s in SLOTS}
    with ProcessPoolExecutor(6) as pool:
        for (s,i,m),item in zip(jobs,pool.map(trial,jobs),strict=True):
            data[s].append(item)
            if s==SLOTS[-1]:
                print('completed',4*len(data[s]),flush=True)
    check(capture.seal()==pins and info==plan(),'changed evidence')
    emit(OUT/'predictions.json',data)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(raw):
    return {s:[dict(left=item['left'],mode=item['mode'],geometry=item['geometry'],
                    result=engine.grade(item['record'])) for item in data] for s,data in raw.items()}


def summarize(rows):
    check(list(rows)==list(SLOTS) and all(len(items)==len(CASES) for items in rows.values()),
          'incomplete comparison')
    control = read(SOURCE/'scores.json')
    groups = []
    for k,(index,mode) in enumerate(CASES):
        results = []
        for s,items in rows.items():
            item = items[k]
            check(item['left']==list(LEFT[index]) and item['mode']==mode,'unmatched position')
            rate.review(dict(item,mode=LOAD,rate=RATE),LOAD,RATE)
            r = item['result']
            if (index,mode)==(4,'both'):
                check(r==control[s][rate.SCHEDULES.index((LOAD,RATE))]['result'],'terminal control drift')
            results.append(r)
        groups.append(dict(left=list(LEFT[index]),mode=mode,completed=sum(r['completed'] for r in results),
            loaded=sum(r['last_tick']>128 for r in results),stops=[r['last_tick'] for r in results],
            alarms=[r['alarms'] for r in results],
            peak_mm=max((max(r['max_drift_mm']) for r in results if r['max_drift_mm']),default=None)))
    passing = [i for i,g in enumerate(groups) if g['completed']==len(SLOTS)]
    return dict(trials=len(SLOTS)*len(CASES),controls=4,groups=groups,passing=passing,
                selected=passing[0] if passing else None,authority=False,qualification=False,new_cuts=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'changed dynamics')
    rows = grade(read(OUT/'predictions.json'))
    s = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(s,lock=pin,scores=sha(OUT/'scores.json')))
    print(s['passing'],'seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected seal')
        score(sys.argv[2])
