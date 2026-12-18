"""Reconcile full reference paths with the live interior calls without repeating the comparison."""
from pathlib import Path
import sys

import phase4_reference_effect as original
import phase4_reference_segments as segments
from phase4_reference_effect import HOME,DATA,ROOT,SOURCE,SLOTS,trial,read,sha,emit,check,lock,optical

ID = 'phase4_reference_effect_v2'
OUT = DATA/ID
PIN = 'db14809e74a97a138b03865b4eaf5a1f31f0f57a30edb5d9692ee7b89b10ed1c'


def plan():
    files = [Path(__file__),Path(segments.__file__),segments.WORKER]
    return dict(id=ID,source=PIN,prior=original.plan(),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='V1 score rejected an equality of two different counters. Keep every sealed '
               'prediction from V1. Independently count sampled interiors on both segments of '
               'all four V14 initial images. Check these against the live counts and the total '
               'paths against the interiors plus the initial unsampled endpoint. No change to '
               'any decision, label or challenge. No new selection or trial credit.')


def verify():
    check(sha(original.OUT/'lock.json')==PIN and read(original.OUT/'lock.json')==lock(original.OUT)
          and read(original.OUT/'start.json')==original.plan(),'different original comparison')


def predict():
    verify()
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    traces = {}
    with segments.sensor.channel(segments.sensor.ADAPTER.v.optical.PY,segments.WORKER) as ask:
        for i in (0,2):
            names = SLOTS[i:i+2]
            images = [optical.image(*optical.load_slot(trial.ID,n)[:3],'pair') for n in names]
            both = ask(segments.WINDOW.FOCAL,[p for p,h in images])
            for slot,(_,h),part in zip(names,images,both,strict=True):
                traces[trial.ID+'/'+slot] = dict(part,digest=h)
    check(plan()==info,'changed traces')
    emit(OUT/'predictions.json',traces)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    proofs = read(SOURCE/'resume/scores.json')
    aligned = {}
    full = sampled = 0
    for key,visits in rows.items():
        v = visits['pair']
        p = proofs[key.split('/')[1]]['visits']['pair']
        live = dict(digest=p['reference_hash'],raw=p['wide'],sampling=p['sampling'])
        check(not segments.reconcile(live,v['trace'],v),'abbreviated initial path')
        count = sum(part['rays'] for part in v['trace']['parts'])
        check(v['rays']==count+1,'unexpected unsampled path')
        full += v['rays']
        sampled += count
        # Adapt only the definition of the rays field at the original summary boundary.
        # The archived record keeps the full path and both independently counted segments.
        aligned[key] = dict(visits,pair=dict(v,rays=count))
    return dict(original.summarize(aligned),path_points=full,interior_samples=sampled)


def score(pin):
    verify()
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed segment counts')
    traces = read(OUT/'predictions.json')
    rows = {k:optical.grade(k,v,{}) for k,v in read(original.OUT/'predictions.json').items()}
    check(list(rows)==list(traces),'different slots')
    for k,v in rows.items():
        v['pair']['trace'] = traces[k]
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(sys.argv[2])
