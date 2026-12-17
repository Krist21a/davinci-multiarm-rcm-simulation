"""Fixed response and shared field of view on known terminal images, without changing frozen READ."""
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','learn','vision')]
import phase4_distal_wall_worker as worker
import phase4_distal_field as field
import phase4_endpoint_wall_replay as old
from phase4_endpoint_wall_replay import (ROOT,HOME,DATA,read,sha,emit,check,lock,paired,prior,WINDOW,
                                         sources,truth)

ID = 'phase4_distal_wall_v1'
OUT = DATA/ID
BASE = HOME/field.ID
PIN = 'c047fc64ef7204e1a9e10f48b89f4f7e9e7eb67f619f5ebff33f1d1d8fe9887f'
SETTINGS = tuple((g,.20,m,p) for g,m in worker.SETTINGS for p in old.BANK.MODES)


def registration():
    report = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and report==dict(field.summarize(read(BASE/'scores.json')),
          scores=sha(BASE/'scores.json'),lock=sha(BASE/'lock.json')) and not report['passed']
          and read(BASE/'start.json')==field.registration(),'different parent evidence')
    rows = read(BASE/'scores.json')
    check([(g,m) for j,(g,z,m) in enumerate(field.SETTINGS) if z==.20 and all(x[j][0] for x in rows.values())]
          ==list(worker.SETTINGS),'incomplete distal fields')
    files = [Path(__file__),Path(field.__file__),Path(worker.__file__),Path(worker.grid.stride.__file__)]
    return dict(id=ID,parent=PIN,settings=list(map(list,SETTINGS)),sources={
        p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='All seventeen registered fields with supported row ten on all known terminal shots '
               'at the current 200 mm depth range. Evaluate all six previously defined physical wall '
               'positions, without changing an aperture veto, the deployed scale, or any label. Each '
               'candidate must have the same fixed response, lattice phase and ray on every image, '
               'with every full image certified and in 0.80 mm agreement with the two stationary '
               'measurements, narrow and physical target. Require zero paired false positives. '
               'Rank first by covered targets, then standalone false calls, worst error and order. '
               'Known development inputs. No online selection, motion, training or qualification.')


def predict():
    plan = registration()
    samples = list(sources())
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    sensor = prior.base.trial.sensor
    rows = {}
    with sensor.channel(sensor.ADAPTER.v.optical.PY,Path(worker.__file__)) as ask:
        for name,(ref,post,intact) in samples:
            pins = list(map(paired.host.optics.fingerprint,(ref,post,intact)))
            rows[name] = dict(pins=pins,measurement=ask(WINDOW.FOCAL,[ref,post]))
            check(pins==list(map(paired.host.optics.fingerprint,(ref,post,intact))),'changed image')
            print('read',name,flush=True)
    check(plan==registration(),'changed design')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    known = read(HOME/old.ID/'scores.json')
    check(list(rows)==list(known) and all(len(x)==len(SETTINGS) for x in rows.values()),'lost sample')
    complete = sum(i['state']==[9]*3 for i in known.values())
    labels = {k:truth(k) for k in known}
    ranks = []
    for j,setting in enumerate(SETTINGS):
        hits,covered,errors,partial,unsafe,distal = 0,0,[],0,0,0
        for name,series in rows.items():
            state,candidate,values = labels[name]
            x = series[j]
            distal += int(x[0])
            if x[1] is None:
                continue
            mm,lo,hi = x[1:]
            check(x[0] and 8.5<lo<=mm<=hi<10.5 and hi-lo<=.5,'invalid endpoint')
            if state==[8,8,9]:
                partial += 1
                unsafe += int(candidate)
            else:
                errors.append(abs(mm-9.))
                hits += int(candidate and max(abs(mm-v) for v in [9.,*values])<=.8)
                covered += int(lo<=9.<=hi)
        ranks.append(dict(hits=hits,covered=covered,partial=partial,unsafe=unsafe,distal=distal,
                          worst=max(errors,default=None)))
    choices = [i for i,r in enumerate(ranks) if r['hits']==complete and r['unsafe']==0]
    def rank(i):
        v = ranks[i]
        return -v['covered'],v['partial'],v['worst'],i
    selected = list(SETTINGS[min(choices,key=rank)]) if choices else None
    return dict(cases=len(known),complete=complete,options=len(SETTINGS),eligible=len(choices),
                best=max(r['hits'] for r in ranks),max_distal=max(r['distal'] for r in ranks),
                choice=ranks[min(choices,key=rank)] if choices else None,selected=selected,passed=bool(choices),new_cuts=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration(),'changed predictions')
    predictions = read(OUT/'predictions.json')
    reference = read(HOME/old.ID/'scores.json')
    rows = {}
    for name,images in sources():
        pair = predictions[name]
        check(pair['pins']==list(map(paired.host.optics.fingerprint,images))
              and pair['measurement']['before']['event']['status']==reference[name]['before']
              and old.BANK.locate(*images[1])==reference[name]['front'] and all(reference[name]['controls']),
              'wrong inputs')
        data = rows[name] = []
        for obs,(g,m) in zip(pair['measurement']['after'],worker.SETTINGS,strict=True):
            event = obs['event']
            check(event['setting']==[g,.2] and event['digest']==paired.host.optics.fingerprint(
                  worker.grid.NATIVE(*images[1],(g,.2))) and event['flags'][-1][-1]=='1'
                  and obs['front']==reference[name]['front'],'different field')
            for key in old.BANK.MODES:
                fresh = obs['results'][key]
                endpoint = fresh is not None and fresh['status']=='TARGET_CERT'
                data.append([True,*([fresh['mm'],*fresh['interval']] if endpoint else [None])])
    check(list(predictions)==list(rows),'changed sample list')
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed predictions')
        score(sys.argv[2])
