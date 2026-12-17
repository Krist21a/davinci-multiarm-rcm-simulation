"""Chronological development replay on four recent noise cohorts including all interruptions."""
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_hold_face as trial
from phase4_hold_face import HOME,ROOT,DATA,read,sha,check,emit,source,baseline,control,warm,io,SHAPE,CHOICE,WORKER
from phase4_hold_contour import STEPS,NEAR,previous,sensor,residuals,errors

ID = 'phase4_hold_recent_v1'
OUT = DATA/ID
BASE = HOME/trial.ID
PIN = 'de932234a7cb97244a02917f1b7e6332ced887c6d2d474f6bb6c4d3366c9c1c3'
review = source.review
COHORTS = dict(zip((m.ID for m in review.GROUPS),review.PINS,strict=True))
NAMES = review.NAMES
SHORT = {NAMES[3]:144,NAMES[11]:144,NAMES[12]:180,NAMES[14]:144}


def settings():
    return patch.multiple(source,COHORTS=COHORTS,NAMES=NAMES,SHORT=SHORT)


def registration():
    proof = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==trial.registration()
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),
                                              predictions=sha(trial.OUT/'predictions.json'))
          and proof==dict(trial.summarize(read(BASE/'scores.json')),scores=sha(BASE/'scores.json'),
                          lock=sha(BASE/'lock.json')),'changed prior experiment')
    plan = review.registration()
    check(list(SHORT)==plan['missing'] and set(NAMES).isdisjoint(source.NAMES)
          and len(NAMES)==len(set(NAMES))==16,'wrong cases')
    for name in NAMES:
        group,slot = name.split('/')
        lock = read(HOME/group/'lock.json')
        score = read(HOME/group/'audit/scores.json')[slot]
        check(score['support']['steps']==SHORT.get(name,249)
              and all((slot+'/'+tag+'.npz' in lock)==(step<=SHORT.get(name,249)) for tag,step in STEPS.items()),
              'missing or additional image')
    files = [Path(__file__),Path(trial.__file__),WORKER,Path(source.__file__),Path(previous.__file__),
             Path(control.__file__),Path(baseline.__file__)]
    for key in ('start','lock','summary','scores'):
        p = BASE/(key+'.json')
        check(sha(p)==sha(trial.OUT/p.name),'different copy')
        files.append(p)
    files = {p.relative_to(ROOT).as_posix():sha(p) for p in files}
    files.update(plan['sources'])
    return dict(id=ID,parent=PIN,files=files,names=NAMES,short=SHORT,
                design='No changes to the detector, camera or thresholds. Apply to all 16 histories of '
                       'the four recent development cohorts including 4 interruptions. The parked '
                       'images were examined during alignment selection. These are not independent '
                       'mechanical families, calibration or qualification. Use all 130 physical images, '
                       '16 next-cohort uncut comparisons and 28 empty-depth controls. One synthetic '
                       'startup. Require all physical readings in band, confirmed after prediction '
                       'lock, missing depth refused and all 174 calls <=200 ms. Count first stops and '
                       'require 16 complete histories for continuity. Preserve the original 200 ms result. '
                       'Separately report the same physical and missing-depth checks without a clock '
                       'veto for the paused simulation development path. No authority or online timing credit.')


def packets(name):
    with settings():
        return source.packets(name)


def predict():
    plan = registration()
    grid = source.axes(CHOICE)
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    rows = {}
    with patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE,send=source.transmit),warm(
            source.sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        for name in NAMES:
            row = rows[name] = {}
            for tag,raw in packets(name).items():
                t0 = perf_counter_ns()
                pair = tuple(source.select(p,grid) for p in raw)
                ids = [source.sensor.optics.fingerprint(p) for p in pair]
                reply = ask(CHOICE,pair)
                check(reply.pop('alignment')==CHOICE,'wrong field')
                row[tag] = dict(reply=reply,ids=ids,ms=(perf_counter_ns()-t0)*1.e-6)
    check(plan==registration(),'different files')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def one(name,events):
    with settings():
        row = source.one(name,events)
        nodes = source.support(name)
    pose = sensor.validate_camera(read(HOME/name.split('/')[0]/'registration.json')['station'])
    for tag,item in row.items():
        reply = events[tag]['reply']
        if tag not in ('arrival','absent'):
            check(reply['points']==events['arrival']['reply']['points'],'reference drift')
            item['counts'] = reply['filter']
        if tag in STEPS:
            current = reply if tag=='arrival' else reply['current']
            item['errors_px'] = residuals(current['points'],previous.locations(nodes[STEPS[tag]-1],pose))
    return row


def functional(rows,stop):
    """A slow correct reading is only usable in a stepped, stationary development replay."""
    def correct(key,item):
        if key in ('absent','lost'):
            return item['action']=='missing' and item['physical'] is None
        return item['action']=='in_band' and bool(item['physical'] and item['physical']['agrees'])
    counts = {'complete':0,'interrupted':0,'stopped':0}
    usable,timely,total = 0,0,0
    for name,row in rows.items():
        failed = any(not correct(k,v) for k,v in row.items() if k in STEPS)
        counts['stopped' if failed else 'interrupted' if name in stop else 'complete'] += 1
        usable += sum(correct(k,v) for k,v in row.items())
        timely += sum(v['ms']<=200. for v in row.values())
        total += len(row)
    return dict(counts,calls=total,verified=usable,all_available=usable==total,
                timely_200_ms=timely,continuous=counts['complete']==len(rows))


def summarize(rows):
    with settings():
        report = control.summarize(rows)
    by_tag = {t:errors([r[t]['errors_px'] for r in rows.values() if t in r]) for t in STEPS}
    near = errors([r[t]['errors_px'] for r in rows.values() for t in NEAR if t in r])
    check(report['calls']==174 and report['near_samples']==77
          and report['complete_possible']==12 and report['stages']['lost']['n']==12,'changed support')
    return dict(report,passed=report['endpoint'] and report['complete']==len(NAMES),
                errors_px=by_tag,near_px=near,development_only=True,functional=functional(rows,SHORT))


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and read(OUT/'start.json')==registration(),'changed predictions')
    predictions = read(OUT/'predictions.json')
    check(list(predictions)==NAMES,'incomplete trials')
    rows = {name:one(name,predictions[name]) for name in NAMES}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report['endpoint'],report['first_stop'],report['near_verified'],report['column14'],report['near_px'])
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        registration()
        control.smoke(WORKER)
        print('verified',ID,sum(len(packets(n)) for n in NAMES),flush=True)
    elif sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --check, --predict or --score PIN')
        score(sys.argv[2])
