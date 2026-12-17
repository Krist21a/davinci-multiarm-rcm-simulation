"""Only after the optical lock, measure foreground depth on the HD material columns."""
from pathlib import Path
import sys

import numpy as np

import phase4_hold_transfer as source
from phase4_hold_transfer import ROOT,HOME,DATA,read,sha,check,emit,sensor,NAMES,STEPS
from phase4_work_hold import projection,work

ID = 'phase4_hold_depth_v1'
BASE = HOME/source.ID
OUT = DATA/ID
PIN = '28c04d28b09132fdfb1b819773ffb5378d7a8b075d5f5cde1280335db5aa910d'
NEAR = ('near','verify','adjusted','settled','open','advanced')
COLS = ('1','9','14','22')


def registration():
    check(read(BASE/'start.json')==source.registration() and sha(BASE/'summary.json')==PIN
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),
                                              predictions=sha(source.OUT/'predictions.json'))
          and read(BASE/'summary.json')==dict(source.summarize(read(BASE/'scores.json')),
                                                lock=sha(BASE/'lock.json'),scores=sha(BASE/'scores.json')),
          'different optical transfer')
    files = [Path(__file__),Path(source.__file__)]
    for key in ('start','lock','scores','summary'):
        p = BASE/(key+'.json')
        check(sha(p)==sha(source.OUT/p.name),'different copy')
        files.append(p)
    return dict(id=ID,parent=PIN,files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='Post-lock diagnosis on every available real WORK exposure. Compare noisy measured '
                       'depth at the projection of each physical station to the material centre at the '
                       'same step. Keep the prior 3 mm foreground definition. Report invalid pixels and '
                       'optical availability separately. This cannot identify the object or certify a '
                       'visible, correctly tracked station. No optical decision, training or control.')


def one(name,optical):
    group,slot = name.split('/')
    frames = source.frames(name)
    nodes = source.support(name)
    folder = DATA/group/slot
    lock = read(HOME/group/'lock.json')
    pose = sensor.validate_camera(read(HOME/group/'registration.json')['station'])
    check(sha(folder/'result.json')==lock[slot+'/result.json'],'changed monitor')
    trace = read(folder/'result.json')['monitor']
    log = read(folder/'run.json')
    result = {}
    for tag,step in STEPS.items():
        if step>len(nodes):
            continue
        frame = log['observations'][tag] if tag in log['observations'] else log[tag]
        check(frame['steps']==step and frame['stamp']==trace[step-1]['time_s'],'wrong support sample')
        result[tag] = dict(residual_mm=projection(nodes[step-1],pose,frames[tag][1],work.FOCAL),
                           lifted=optical[tag]['depth'],action=optical[tag]['action'])
    return result


def stats(items):
    columns = {}
    for index,column in enumerate(COLS):
        measured = []
        for item in items:
            depth = item['residual_mm']
            check(np.shape(depth)==(4,4) and len(item['lifted'])==4 and 0<=item['lifted'][index]<=4,
                  'missing depth record')
            measured.extend(row[index] for row in depth if row[index] is not None)
        check(np.isfinite(measured).all(),'nonfinite depth')
        columns[column] = dict(sites=4*len(items),invalid=4*len(items)-len(measured),
                               foreground=sum(v<=-3. for v in measured),
                               median_mm=float(np.median(measured)) if measured else None,
                               lifted=sum(item['lifted'][index] for item in items))
    return columns


def summarize(rows):
    check(list(rows)==NAMES,'different sample')
    optical = read(BASE/'scores.json')
    for name,events in rows.items():
        check(list(events)==[tag for tag in STEPS if tag in optical[name]],'missing stop')
        for tag,item in events.items():
            check(item['lifted']==optical[name][tag]['depth'] and item['action']==optical[name][tag]['action'],
                  'different optical verdict')
    stages = {tag:stats([row[tag] for row in rows.values() if tag in row]) for tag in STEPS}
    total = sum(map(len,rows.values()))
    return dict(stages=stages,frames=total,sites=16*total,
                near=stats([v for row in rows.values() for tag,v in row.items() if tag in NEAR]),
                diagnostic=True,qualification=False,authority=False,new_families=0)


if __name__=='__main__':
    check(sys.argv[1:]==['--diagnose'],'expected --diagnose')
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    optical = read(BASE/'scores.json')
    rows = {name:one(name,optical[name]) for name in NAMES}
    check(plan==registration(),'source changed')
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,start=sha(OUT/'start.json'),scores=sha(OUT/'scores.json')))
    print(report['frames'],report['near'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)
