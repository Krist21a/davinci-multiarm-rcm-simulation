"""Measure column 14 using a separate P1 face segmentation under the original motion checks."""
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_hold_measured as prior
from phase4_hold_measured import (HOME,ROOT,DATA,read,sha,check,emit,control,source,baseline,NAMES,
                                  warm,io,SHAPE,CHOICE)

ID = 'phase4_hold_face_v1'
OUT = DATA/ID
WORKER = ROOT/'scripts/learn/phase4_hold_face_worker.py'
BASE = HOME/prior.ID
PIN = 'e419d052e24b9773b5eefca03783dacacc0be79ad2eec927de3ff8d5024fc7e5'


def registration():
    proof = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==prior.registration()
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),
                                              predictions=sha(prior.OUT/'predictions.json'))
          and proof==dict(prior.summarize(read(BASE/'scores.json')),scores=sha(BASE/'scores.json'),
                          lock=sha(BASE/'lock.json')) and proof['near_verified']==191,
          'changed prior experiment')
    files = [Path(__file__),Path(prior.__file__),prior.WORKER,WORKER,baseline.WORKER,baseline.OPTICAL,
             ROOT/'scripts/vision/phase4_plain_read.py',ROOT/'scripts/learn/s1b_planes_v4.py']
    for key in ('start','lock','summary','scores'):
        p = BASE/(key+'.json')
        check(sha(p)==sha(prior.OUT/p.name),'different copy')
        files.append(p)
    return dict(id=ID,parent=PIN,files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='Same 452 calls in 36 known histories, including two interruptions. Each frame '
                       'uses the existing P1 optical face test and positive observed depth to segment '
                       'column 14, both at reference and current time. Never choose between segmenters '
                       'by outcome. Keep the HD visibility and both optical motion gates. Use the same '
                       'erosion, neighbourhood, minimum support, depth fit and width tests. Require '
                       'positive depth at centre within 3 mm of the fit. Reproduce original pixels, '
                       'matches, and all XYZ in the three other columns. One synthetic warmup. Require '
                       'every real reading in band and verified, every missing depth rejected and '
                       'all 452 calls within 200 ms. Keep the first failure and both interruptions. '
                       'No new families, timing credit, online decisions or qualification.')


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
            for tag,raw in source.packets(name).items():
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


def same_columns(a,b):
    for item in (a,b):
        check(np.shape(item['facts']['xyz'])==(4,4,3),'invalid positions')
    check(a['points']==b['points'] and a['facts']['visible']==b['facts']['visible']
          and all(p[i]==q[i] for p,q in zip(a['facts']['xyz'],b['facts']['xyz'],strict=True)
                  for i in (0,1,3)),'changed point or other measurement')


def compare(a,b):
    same_columns(a,b)
    check((a['current'] is None)==(b['current'] is None),'wrong pair')
    if a['current'] is not None:
        same_columns(a['current'],b['current'])
        check(a['flow_depth']==b['flow_depth'] and dict(a['filter'],depth=b['filter']['depth'])==b['filter'],
              'changed flow gates')


def evidence(name,events,original):
    for tag,event in events.items():
        compare(event['reply'],original[tag]['reply'])
    return baseline.evidence(name,events,original)


def summarize(rows):
    result = baseline.summarize(rows)
    earlier = read(BASE/'scores.json')
    for name,row in rows.items():
        for key,item in row.items():
            old = earlier[name][key]
            check(item['ids']==old['ids'] and item.get('errors_px')==old.get('errors_px'),'changed inputs')
            if 'counts' in item:
                check(dict(item['counts'],depth=old['depth'])==old['counts']
                      and all(item['depth'][i]==old['depth'][i] for i in (0,1,3)),'changed veto or column')
            else:
                check(all(item['depth'][i]==old['depth'][i] for i in (0,1,3)),'changed other columns')
    return result


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and read(OUT/'start.json')==registration(),'changed predictions')
    predictions = read(OUT/'predictions.json')
    original = read(prior.OUT/'predictions.json')
    check(list(predictions)==list(original)==NAMES,'incomplete trials')
    rows = {name:evidence(name,predictions[name],original[name]) for name in NAMES}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report['endpoint'],report['first_stop'],report['near_verified'],report['column14'],report['near_px'])
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        registration()
        control.smoke(WORKER)
        print('verified',ID,flush=True)
    elif sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --check, --predict or --score PIN')
        score(sys.argv[2])
