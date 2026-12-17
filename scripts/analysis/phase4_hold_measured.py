"""Keep the previous motion checks and compare optical and transported depth centres."""
from contextlib import contextmanager
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_hold_contour as baseline
from phase4_hold_contour import HOME,ROOT,DATA,check,read,sha,emit,control,source,NEAR,NAMES
from phase4_hold_local import io,SHAPE,CHOICE

ID = 'phase4_hold_measured_v1'
OUT = DATA/ID
WORKER = ROOT/'scripts/learn/phase4_hold_measured_worker.py'
BASE = HOME/baseline.ID
PIN = 'ebaba5ec3fbdd3e415b977f5a572696adefbaabcca86f1d0b232087ae492dc94'
channel = io.channel


def registration():
    proof = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==baseline.registration()
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),
                                              predictions=sha(baseline.OUT/'predictions.json'))
          and proof==dict(baseline.summarize(read(BASE/'scores.json')),scores=sha(BASE/'scores.json'),
                          lock=sha(BASE/'lock.json')) and proof['improved'] and proof['near_verified']==185,
          'changed prior experiment')
    files = [Path(__file__),Path(baseline.__file__),WORKER,baseline.WORKER,baseline.OPTICAL]
    for key in ('start','lock','summary','scores'):
        p = BASE/(key+'.json')
        check(sha(p)==sha(baseline.OUT/p.name),'different copy')
        files.append(p)
    return dict(id=ID,parent=PIN,files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                design='Same 452 calls, all 36 development histories including both interruptions. '
                       'Require identical detectors, visibility, forward-backward cycle, agreement, '
                       'original flow-depth counts and references. Only after all gates pass, centre '
                       'the unmodified depth estimator at the observed image coordinate of column 14 '
                       'instead of the transported coordinate. Keep all other columns unchanged. '
                       'Before any recorded image exercise one zero-depth synthetic pair as a startup '
                       'check. Require every recorded call <=200 ms, all missing-depth examples refused, '
                       'all real readings in band and independently confirmed. First failure terminates '
                       'continuity, no selection, no control authority or online timing credit.')


@contextmanager
def warm(*args):
    with channel(*args) as ask:
        rgb,z = np.zeros((*SHAPE,3),np.uint8),np.zeros(SHAPE,np.float32)
        t0 = perf_counter_ns()
        blank = ask(CHOICE,[(rgb,z),(rgb+1,z)])
        check(blank['alignment']==CHOICE and all(item['measurement']['action']=='missing' and
              item['points']==[None]*4 for item in (blank,blank['current'])),'invalid startup check')
        print('synthetic startup ms',(perf_counter_ns()-t0)*1.e-6,flush=True)
        yield ask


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


def compare(a,b):
    check(all(a[k]==b[k] for k in ('points','facts','measurement'))
          and (a['current'] is None)==(b['current'] is None),'changed reference')
    if a['current'] is not None:
        check(a['current']['points']==b['current']['points']
              and dict(a['filter'],depth=a['flow_depth'])==b['filter']
              and all(a['filter']['depth'][i]==b['filter']['depth'][i] for i in (0,1,3)),
              'different optical match')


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
                check(dict(item,ms=old['ms'])==old,'changed single image')
    return result


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and read(OUT/'start.json')==registration(),'changed predictions')
    predictions = read(OUT/'predictions.json')
    original = read(baseline.OUT/'predictions.json')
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
