"""Check same-path decisions on both sealed development cohorts, without moving any arm."""
from pathlib import Path
import sys

import phase4_second_outcome as previous
from phase4_second_outcome import previous as approach_audit
import phase4_functional_path as policy
from phase4_second_outcome import HOME,DATA,ROOT,read,sha,emit,check,GROUPS,SLOTS,exp,TAGS,NAMES,stops

ID = 'phase4_functional_path_v1'
OUT = DATA/ID
SOURCE = HOME/previous.ID
PIN = 'f0767948e2a6f844aa09c1ccd21884603d5ea70f734075844c9f161804081f31'


def registration():
    r = read(SOURCE/'summary.json')
    check(sha(SOURCE/'summary.json')==PIN and read(SOURCE/'start.json')==previous.registration()
          and r['scores']==sha(SOURCE/'scores.json') and r['lock']==sha(SOURCE/'lock.json'),
          'changed comparison')
    files = [Path(mod.__file__) for mod in (policy,previous,policy.adjustment,policy.path,policy.stage)]
    return dict(id=ID,source=PIN,files={p.relative_to(ROOT).as_posix():sha(p) for p in [*files,Path(__file__)]},
                design='Known history replay on all eight reviewed first bites. Both parked frames must '
                       'support the same closed approach with full travel, limits and clearance checks. '
                       'On the five actual near pairs, require the approach to match the observed pose, '
                       'both near views and the uncut directions to support a common adjustment. Only the '
                       'latest frame proposes a pose. Record original repeatability measures separately. '
                       'Require both independently verified static projections for each accepted near pair. '
                       'No predictions past a missing view. Never use direct remote cutting, issue commands, '
                       'change historical outcomes or claim a live second stroke.')


def predict():
    setup = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',setup)
    constants = exp.first.reach.constants()
    settings = read(HOME/exp.ID/'registration.json')['binding']['settings']
    predictions = {}
    for g in GROUPS:
        audit = approach_audit if g==exp.base else stops.audit
        batch,_,views = audit.replay.verify(g,read(HOME/g.ID/'continuation/summary.json')['lock'])
        for name in SLOTS:
            log = read(g.OUT/name/'run.json')
            frames = views[name]['landmarks']
            station = batch['station']
            def inputs(pair):
                return [frames[k] for k in pair],[log[k] for k in pair]
            row = predictions[g.ID+'/'+name] = dict(near_available=all(k in frames for k in TAGS[1]))
            try:
                plan = row['approach'] = policy.approach(*inputs(TAGS[0]),station,*constants[:2])
                if row['near_available']:
                    row['start'] = policy.closed_start(log['observations']['settled'],plan,*inputs(TAGS[1]),
                                                       station,*constants,settings)
            except ValueError as exc:
                row['refusal'] = str(exc)
    check(registration()==setup,'different inputs')
    emit(OUT/'predictions.json',predictions)
    emit(OUT/'lock.json',approach_audit.replay.lock(OUT))
    print(sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    check(list(rows)==NAMES,'incomplete history')
    source = read(SOURCE/'scores.json')
    for name,v in rows.items():
        check(v['near_available']==('near' in source[name])
              and v['corroborated']==bool('start' in v and 'near' in source[name]
                  and all(s['passed'] for s in source[name]['near']))
              and ('start' not in v or ('approach' in v and v['near_available'] and 'refusal' not in v))
              and (('refusal' in v)==('approach' not in v or v['near_available'] and 'start' not in v)),
              'wrong decision history')
    return dict(histories=len(rows),approaches=sum('approach' in v for v in rows.values()),
                observed_near=sum(v['near_available'] for v in rows.values()),
                closed_starts=sum('start' in v for v in rows.values()),
                corroborated=sum(v['corroborated'] for v in rows.values()),
                unsupported=sum('start' in v and not v['corroborated'] for v in rows.values()),
                original_approach_disagreements=sum('approach' in v and
                     not v['approach']['comparison']['precise_pair'] for v in rows.values()),
                actual_second_bites=0,online=False,authority=False,qualification=False)


def score(pin):
    lock = approach_audit.replay.lock
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration() and lock(previous.OUT)==read(SOURCE/'lock.json'),
          'unverified candidates')
    rows = read(OUT/'predictions.json')
    proposals = read(previous.OUT/'predictions.json')
    source = read(SOURCE/'scores.json')
    for name,row in rows.items():
        if 'start' in row:
            check(row['start']['goal_q']==proposals[name]['near'][-1]['start_q'],'different closed pose')
        row['corroborated'] = bool('start' in row and all(v['passed'] for v in source[name]['near']))
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected sealed predictions')
        score(sys.argv[2])
