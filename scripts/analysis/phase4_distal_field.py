"""Fixed response and shared field of view on known terminal images, without changing frozen READ."""
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','learn','vision')]
import phase4_distal_field_worker as worker
import phase4_endpoint_wall_replay as old
from phase4_endpoint_wall_replay import (ROOT,HOME,DATA,read,sha,emit,check,lock,paired,prior,WINDOW,
                                         sources,truth)

ID = 'phase4_distal_field_v1'
OUT = DATA/ID
BASE = HOME/old.ID
PIN = '73d3426594f44764493b5227ebf1a082e7bad72791f22e4a490a17c962f6095b'
SETTINGS = tuple((*x,m) for x in worker.SETTINGS for m in worker.MODES)


def registration():
    report = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and report==dict(old.summarize(read(BASE/'scores.json')),
          scores=sha(BASE/'scores.json'),lock=sha(BASE/'lock.json')) and not report['passed']
          and read(BASE/'start.json')==old.registration(),'different parent evidence')
    files = [Path(__file__),Path(old.__file__),Path(worker.__file__),Path(worker.grid.stride.__file__)]
    return dict(id=ID,parent=PIN,settings=list(map(list,SETTINGS)),sources={
        p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Use the same original reference and all ten known endpoint exposures from the wall '
               'diagnostic. Compare native and shared crop centres, all stride phases, native and '
               'near depth ranges and eight uniform responses, without moving a decoded point. '
               'Same setting across all images. Require a genuine target interval from the frozen '
               'reader on every complete image with supported distal planes, within 0.8 mm of truth, '
               'both WORK estimates and narrow, and no false paired targets on partials. Rank by '
               'covered full images, standalone false targets, worst error, then recorded order. '
               'Retain the independent raw aperture and intact/missing-depth vetoes. No online '
               'selection, retries, motion, parameter fitting, qualification or reclassification.')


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
    known = read(BASE/'scores.json')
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
                selected=selected,passed=bool(choices),new_cuts=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration(),'changed predictions')
    predictions = read(OUT/'predictions.json')
    reference = read(BASE/'scores.json')
    rows = {}
    for name,images in sources():
        pair = predictions[name]
        check(pair['pins']==list(map(paired.host.optics.fingerprint,images))
              and pair['measurement']['before']['event']['status']==reference[name]['before']
              and old.BANK.locate(*images[1])==reference[name]['front'] and all(reference[name]['controls']),
              'wrong inputs')
        digests = {s:paired.host.optics.fingerprint(worker.grid.NATIVE(*images[1],s)) for s in worker.SETTINGS}
        data = rows[name] = []
        for event,(gain,z,_) in zip(pair['measurement']['after'],SETTINGS,strict=True):
            check(event['setting']==[gain,z] and event['digest']==digests[gain,z],'incorrect response')
            endpoint = event['status']=='TARGET_CERT'
            data.append([event['flags'][-1][-1]=='1',*([event['mm'],*event['interval']] if endpoint else [None])])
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
