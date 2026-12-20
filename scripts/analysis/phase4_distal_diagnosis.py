"""Locate losses at the native aperture, station, and certificate checks. No control output."""
from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_slit_profile_archive as archive
import phase4_distal_diagnosis_worker as worker
from phase4_slit_profile_archive import ROOT,DATA,HOME,exp,prev,study,read,sha,check,lock,emit,fingerprint
from phase4_distal_diagnosis_worker import projection,SETTINGS

ID = 'phase4_distal_diagnosis_v1'
OUT = DATA/ID
PIN = '1756681735a10ecd842c087b798105e8ae926a3f88be7752d8706793d9476d1c'
PRIMARY = prev.INDEX
PREVIOUS = 'phase4_visual_chain_v7'


def plan():
    old = archive.plan()
    keys = []
    for p in (study,archive):
        root = HOME/p.ID
        s = read(root/'summary.json')
        check(sha(root/'summary.json')==(archive.PIN if p is study else PIN)==sha(p.OUT/'summary.json')
              and sha(root/'scores.json')==s['scores']==sha(p.OUT/'scores.json') and
              sha(root/'lock.json')==s['lock']==sha(p.OUT/'lock.json'),'changed images')
        keys.extend(read(root/'start.json')['keys'])
    check(len(set(keys))==len(keys)==60 and len(SETTINGS)==17,'missing control')
    paths = [Path(__file__),Path(worker.__file__),Path(archive.__file__)]
    return dict(id=ID,archive=PIN,keys=keys,fields=list(map(list,SETTINGS)),
                inputs={**old['inputs'],**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}},
                design='For every pair in both optical profile screens, retain all 17 previously defined '
                'responses. Keep the unmodified aperture, station tests, reprojection and certificate. '
                'Attribute the first refusal and compare both certified and raw fixed-face results before '
                'reading terminal labels. Compare controls with all 408 historical field observations. '
                'No new gain search, retries, threshold fitting, reference commitment or authorization.')


def packets():
    yield from prev.packets()
    for key in read(HOME/archive.ID/'start.json')['keys']:
        files,folder,d = archive.entry(key)
        with patch.object(exp.sensor,'OUT',folder.parent),patch.dict(exp.sensor.packet.VIEWS,exp.camera.VIEWS):
            def grab(tag,role,i):
                return exp.sensor.load(folder,role,i,'wide',d[tag]['frames'],files)[:2]
            yield key,[grab('pair','arrival',1),grab('fifth','park',4)]


def measure(ask,key,pair):
    pins = list(map(fingerprint,pair))
    rows = ask(prev.WINDOW.FOCAL,pair)['after']
    check(pins==list(map(fingerprint,pair)) and [tuple(v['field']) for v in rows]==list(SETTINGS),
          'different image or field')
    front = projection.aperture.locate(*pair[1])
    estimate = projection.bank.measure(front['banks'],projection.CAL)
    return dict(pins=pins,estimate=estimate,front=front,rows=rows)


def predict():
    cfg = plan()
    rows = {}
    sensor = prev.fields.prior.base.trial.sensor
    with sensor.channel(sensor.ADAPTER.v.optical.PY,Path(worker.__file__)) as ask:
        for key,pair in packets():
            rows[key] = measure(ask,key,pair)
            if len(rows)%10==0:
                print('replayed',len(rows),flush=True)
    check(list(rows)==cfg['keys'] and plan()==cfg,'changed study')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def control():
    return {**read(HOME/study.ID/'scores.json'),**read(HOME/archive.ID/'scores.json')}


def summarize(rows,cfg):
    check(list(rows)==cfg['keys'] and cfg['fields']==list(map(list,SETTINGS)),'changed scope')
    first = read(HOME/prev.ID/'scores.json')
    labels = control()
    groups = {}
    for k,v in rows.items():
        label = labels[k].get('group','full')
        values = v['rows']
        check(labels[k]['pins'][0]==v['pins'][1] and label==v['group'] and
              [a['field'] for a in values]==cfg['fields'] and
              v['estimate']==projection.bank.measure(v['front']['banks'],projection.CAL),
              'changed image or progress')
        if k in first:
            check(first[k]['pins']==v['pins'] and first[k]['fields']==[a['aperture'] for a in values],
                  'changed prior field')
        for x in values:
            raw = x['aperture']
            check(raw['accepted']==(x['stage']=='accepted') and
                  bool(raw['blocked'])==(raw['reason']==worker.VETO) and
                  (not raw['blocked'] or not raw['accepted'] and x['network'] is None) and
                  (not raw['accepted'] or x['original']['status']==x['revised']['status']=='TARGET_CERT'
                  and abs(x['revised']['mm']-v['estimate']['mm'])<=1.e-4),'inconsistent certificate')
        groups.setdefault(label,[]).append(v)
    check({k:len(v) for k,v in groups.items()}==dict(full=47,partial=5,earlier=8),'changed counts')
    report = {}
    for name,items in groups.items():
        report[name] = [dict(stages=dict(Counter(q['stage'] for q in group)),
            original=sum((q['original'] or {}).get('status')=='TARGET_CERT' for q in group),
            covered=sum(bool(q['original'] and q['original']['status']=='TARGET_CERT' and
                        q['original']['interval'][0]<=9.<=q['original']['interval'][1]) for q in group))
            for group in zip(*(x['rows'] for x in items),strict=True)]
    return dict(shots=len(rows),checks=len(rows)*len(SETTINGS),prior_fields=len(first)*len(SETTINGS),
                report=report,authority=False,new_trials=0,qualification=False)


def score(pin):
    cfg = plan()
    check(sha(OUT/'lock.json')==pin and read(OUT/'start.json')==cfg and read(OUT/'lock.json')==lock(OUT)
          and not (OUT/'scores.json').exists(),'unbound predictions')
    rows = read(OUT/'predictions.json')
    labels = control()
    for k,v in rows.items():
        v['group'] = labels[k].get('group','full')
    report = summarize(rows,cfg)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed evidence')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
