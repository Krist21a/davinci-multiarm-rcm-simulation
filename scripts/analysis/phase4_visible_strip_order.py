"""Consume the frozen chord-first optical stream in the predeclared transverse-first order."""
from pathlib import Path
import sys

import phase4_visible_strip_audit as study
from phase4_visible_strip_audit import OUT,sha,read,emit,lock,check,eye

PIN = 'd7f4c1774e83112a864f0aa47ceae74f4225873d94a1a81b6277392d3c08b1d4'
ORDER = tuple(m+'_'+w for m in eye.MODES for w in ('chord','transverse'))


def spec():
    return dict(lock=PIN,source=sha(Path(__file__)),input=list(ORDER),output=list(eye.METHODS),
        reason='The optical writer emits chord first, but the registered comparison expected transverse '
               'first. Require the exact writer sequence, reindex by full field name and check identical '
               'values. The original file, method names, hypotheses, denominators and scoring stay fixed.')


def normalize(item):
    if item is None:
        return None
    rows = []
    for f in item['outputs']:
        x = f['methods']
        check(tuple(x)==ORDER and set(x)==set(eye.METHODS),'different method stream')
        y = {name:x[name] for name in eye.METHODS}
        check(y==x,'reading changed')
        rows.append(dict(f,methods=y))
    return dict(item,outputs=rows)


def verify():
    check(sha(OUT/'lock.json')==PIN and lock(OUT)==read(OUT/'lock.json')
          and study.plan()==read(OUT/'start.json') and not (OUT/'scores.json').exists()
          and not (OUT/'summary.json').exists(),'changed inputs or already scored')


def score(pin):
    verify()
    check(sha(OUT/'order.json')==pin and read(OUT/'order.json')==spec(),'changed adapter')
    study_plan = read(OUT/'start.json')
    values = read(OUT/'predictions.json')
    base = study.prior_rows()
    rows = {n:{k:study.grade(n,k,study_plan['frames'][n][k],normalize(x),base[n][k])
               for k,x in cases.items()} for n,cases in values.items()}
    report = study.summarize(rows,study_plan)
    verify()
    check(sha(OUT/'order.json')==pin and read(OUT/'order.json')==spec(),'adapter changed')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=PIN,order=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--start']:
        verify()
        check(not (OUT/'order.json').exists(),'already registered')
        emit(OUT/'order.json',spec())
        print('seal',sha(OUT/'order.json'),flush=True)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected adapter digest')
        score(sys.argv[2])
