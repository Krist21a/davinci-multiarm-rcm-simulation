"""Does the bilateral aperture effect survive an independent preload and cadence factorial?"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

import phase4_grasp_aperture as angles
from phase4_grasp_aperture import HOME,ROOT,DATA,SLOTS,check,emit,lock,sha,read,capture,engine

ID = 'phase4_grasp_load_rate_v1'
OUT = DATA/ID
PIN = 'b85343694f49b438a55ff860fd8d65df63ff126b86ca212f456b64987ed8f7eb'
LOADS = engine.loads.MODES
POSITION = angles.original.POSITIONS[1]
SCHEDULES = [(mode,rate) for rate in ('pulse','even') for mode in LOADS]


def plan():
    root = HOME/angles.ID
    s = read(root/'summary.json')
    check(sha(root/'summary.json')==PIN and s['scores']==sha(root/'scores.json')
          and read(root/'start.json')==angles.plan() and not s['selected']
          and s['groups']['1_both']['completed']==3 and s['groups']['1_both']['supported_mm']==[1.5]*4,
          'unverified angle screening')
    files = [Path(__file__),Path(angles.__file__),root/'scores.json',root/'summary.json']
    return dict(id=ID,source=PIN,slots=SLOTS,settings={k:list(v) for k,v in LOADS.items()},
        schedules=[list(pair) for pair in SCHEDULES],position=POSITION,
        sources={**angles.plan()['sources'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        design='Retain the previously studied PSM3 -0.30 mm position and both final aperture steps. '
               'Reuse all four independent initial-load conditions from the previous bilateral load '
               'study. Each side pulls 0.20 or 0.25 mm from closure. Only the last preload pose '
               'changes, on tick 8. Require at least 80 percent median transport at tick 128. '
               'Preserve events 196 and 300. Compare 30 paired 0.05 mm commands held for two ticks '
               'versus 60 paired 0.025 mm increments over the same total time, with five shared '
               '0.30 mm waypoints and six additional stationary ticks. Same first alarm and full '
               'preload protections. Reproduce four earlier reference rows exactly. Require 4/4 '
               'holds on both schedules for a cadence-robust setting. A single passing schedule '
               'is a separate mechanistic result. Prescribed tips, no changes to the online '
               'challenge or permissions. No rigid collision, IK, cut or optical certification.')


def path(world,mode,rate):
    check((mode,rate) in SCHEDULES,'unknown schedule')
    delta = np.array(LOADS[mode])-.20
    poses = world.path(POSITION,rate)
    k = engine.PRE+7
    poses[k:,:,:,3] += .001*(delta*np.array([-1.,1.]))[:,None]*world.u
    check(poses.shape==(449,2,3,4) and np.all(poses[k:engine.PRE+353]==poses[k])
          and np.max(np.linalg.norm(np.diff(poses[k-1:,:,:,3],axis=0),axis=-1))<=.00005+1.e-12,
          'changed movement bounds')
    change = poses[engine.PRE+353:,:,:,3]-poses[k,:,:,3]
    travel = 1000.*(change@world.u)*np.array([1.,-1.])
    check(np.allclose(travel,engine.loads.prior.travel(rate),rtol=0.,atol=1.e-8),
          'unmatched support travel')
    return poses


def trial(job):
    slot,mode,rate = job
    folder = capture.OUT/slot
    world = engine.OpenReplay(folder)
    vertices,stats = angles.calibrate(folder)
    angles.adjust(world,'both',vertices)
    poses = path(world,mode,rate)
    world.path = lambda position,schedule: poses
    row = engine.simulate(world,POSITION,rate)
    if row['last_tick']>=128 and row['history']:
        state = row['history'][127]['health']
        deficient = [a+':transport' for j,a in enumerate(engine.ARMS) if
                     state[a].get('moved_mm',0.)<.8*LOADS[mode][j]]
        if deficient and (row['last_tick']>128 or not row['alarms']):
            row.update(last_tick=128,alarms=deficient,history=row['history'][:128])
    return dict(mode=mode,rate=rate,geometry=stats,record=row)


def predict():
    info = plan()
    pins = read(HOME/capture.ID/'lock.json')
    check(capture.seal()==pins,'changed raw inputs')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    jobs = [(slot,m,r) for m,r in SCHEDULES for slot in SLOTS]
    data = {s:[] for s in SLOTS}
    with ProcessPoolExecutor(6) as pool:
        for (s,m,r),row in zip(jobs,pool.map(trial,jobs),strict=True):
            data[s].append(row)
            if s==SLOTS[-1]:
                print('records',4*len(data[s]),flush=True)
    check(plan()==info and capture.seal()==pins,'changed condition')
    emit(OUT/'predictions.json',data)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def review(row,mode,rate):
    r = row['result']
    check(row['mode']==mode and row['rate']==rate==r['mode'] and r['position_mm']==POSITION
          and row['geometry']['max_error_mm']<1.e-6,'wrong load or cadence')
    clean = r['last_tick']-int(bool(r['alarms']))
    period = 2 if rate=='pulse' else 1
    check(-30<r['last_tick']<=419 and (r['alarms'] or r['completed']) and r['completed']==(clean==419)
          and r['supported_mm']==.025*(min(60,max(0,clean-353))//period*period),'changed stop')
    if clean>=128:
        check(len(r['transfer_mm'])==2 and all(
            v>=.8*q for v,q in zip(r['transfer_mm'],LOADS[mode],strict=True)),'insufficient load')
    if r['completed']:
        check(len(r['minimum_deep'])==len(r['retained'])==len(r['max_drift_mm'])==2
              and min(r['minimum_deep'])>=2 and min(r['retained'])>=3 and max(r['max_drift_mm'])<.15
              and r['peak_strain']<=.25,'invalid support')


def summarize(rows):
    check(list(rows)==list(SLOTS) and all(len(v)==len(SCHEDULES) for v in rows.values()),
          'incomplete factorial')
    prior = read(HOME/angles.ID/'scores.json')
    groups = {}
    for i,(mode,rate) in enumerate(SCHEDULES):
        cells = []
        for s,g in rows.items():
            row = g[i]
            review(row,mode,rate)
            if mode=='equal' and rate=='pulse':
                check(row['result']==prior[s]['1_both']['result'],'changed reference')
            cells.append(row['result'])
        groups[mode+'_'+rate] = dict(completed=sum(k['completed'] for k in cells),
            started=sum(k['last_tick']>353 for k in cells),supported_mm=[k['supported_mm'] for k in cells],
            alarms=[k['alarms'] for k in cells],worst_mm=max((max(k['max_drift_mm']) for k in cells
                    if k['max_drift_mm']),default=None))
    passing = [k for k,r in groups.items() if r['completed']==4]
    robust = [m for m in LOADS if all(m+'_'+r in passing for r in ('pulse','even'))]
    return dict(trials=32,controls=4,groups=groups,passing=passing,robust=robust,
                completed=sum(v['completed'] for v in groups.values()),
                new_cuts=0,live_changes=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and plan()==read(OUT/'start.json'),'changed results')
    rows = {s:[dict(mode=r['mode'],rate=r['rate'],geometry=r['geometry'],result=engine.grade(r['record']))
               for r in records] for s,records in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected load comparison seal')
        score(sys.argv[2])
