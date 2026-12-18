"""Verify the sealed reader activation trace, including early returns at segment boundaries."""
from pathlib import Path
import sys

import phase4_reference_route as original
from phase4_reference_route import ROOT,HOME,DATA,NEW,BASE,KEYS,read,sha,emit,check,lock,control,route
from phase4_entry_interpolation import sensor,WINDOW

ID = 'phase4_reference_segments_v1'
OUT = DATA/ID
WORKER = route.WORKER.with_name('phase4_reference_segments_worker.py')
PIN = '910beaf61cdb162fc9233cee26082836f12ac6fd6b473a915bc64401e0f5450a'


def plan():
    files = [Path(__file__),WORKER,Path(original.__file__),control.recent.WORKER,
             control.recent.prior.WORKER,WORKER.with_name('s2u3b1_slit_reader_v5_1.py')]
    root = HOME/original.ID
    check(sha(root/'lock.json')==PIN and read(root/'lock.json')['start']==sha(root/'start.json')
          and read(root/'start.json')==original.plan(),'changed activation study')
    files.extend([root/'start.json',root/'lock.json'])
    return dict(id=ID,parent=PIN,keys=KEYS,
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Post-hoc count audit. Original count equality against both segments failed on 16 '
               'post-cut negatives. Reconstruct both segments from noisy pixels independently of '
               'the integrated process for all 259 exposures. Verify both full-path changed '
               'counts against the previous exhaustively sampled trace when available and actual '
               'prefix counts against the sealed integrated reader. Stop after the first failed '
               'segment exactly as the geometry reader does. No exclusions, motion or Q credit.')


def predict():
    info = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',info)
    rows = {}
    with sensor.channel(sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        pending = []
        for key in KEYS:
            row = rows[key] = {}
            for tag,frame,image in original.observations(key):
                pending.append((row,tag,original.host.optics.fingerprint(image),image))
                if len(pending)==2:
                    a = ask(WINDOW.FOCAL,[p[-1] for p in pending])
                    for (dest,kind,h,_),v in zip(pending,a,strict=True):
                        dest[kind] = dict(v,digest=h)
                    pending.clear()
        if pending:
            dest,kind,h,image = pending[0]
            a,b = ask(WINDOW.FOCAL,[image,image])
            check(a==b,'different final measurement')
            dest[kind] = dict(a,digest=h)
    check(plan()==info,'changed reference')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def reconcile(d,trace,known):
    parts = trace['parts']
    check(trace['digest']==d['digest'] and len(parts) in (0,2),'wrong input')
    for part in parts:
        check(0<=part['changed']<=part['rays'] and part['bad']>=0,'invalid count')
    if known is not None:
        target = known['tests']['axis']
        check(known['digest']==d['digest'] and target['changed']==sum(p['changed'] for p in parts)
              and target['bad']==sum(p['bad'] for p in parts),'different exhaustive trace')
    used = parts[:1] if parts and parts[0]['bad'] else parts
    route.verify(dict(reference=True,raw_action=d['raw'],sampling=d['sampling']))
    check(d['sampling']==dict(mode='axis',calls=1,rays=sum(p['rays'] for p in used),
                              changed=sum(p['changed'] for p in used))
          and (d['raw']=='UNCUT')==(len(used)==2 and not any(p['bad'] for p in used)),
          'different executed sampling')
    return len(used)<len(parts)


def summarize(rows):
    stats = control.summarize(rows)
    previous = read(BASE/'scores.json')
    recent = read(NEW/'scores.json')
    changed = short = count = 0
    for key,items in rows.items():
        check(list(items)==list(previous[key]),'missing exposure')
        for tag,d in items.items():
            check(all(d[k]==previous[key][tag][k] for k in ('raw','reason','digest')),
                  'different actual reader outcome')
            short += int(reconcile(d,d['trace'],recent[key][tag] if key in recent else None))
            count += 1
            if tag=='pair':
                changed += int(d['sampling']['changed']>0)
    return dict(stats,changed=changed,early_exit=short,matched=count,paths=original.paths(),
                verified=stats['passed'] and changed==92 and count==259)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==plan()
          and sha(original.OUT/'lock.json')==PIN and read(original.OUT/'lock.json')==lock(original.OUT),
          'unsealed data')
    recent = read(NEW/'scores.json')
    traces = read(OUT/'predictions.json')
    rows = {k:original.grade(k,v,recent) for k,v in read(original.OUT/'predictions.json').items()}
    check(list(rows)==list(traces),'changed series')
    for k,items in rows.items():
        check(list(items)==list(traces[k]),'different exposures')
        for tag,d in items.items():
            d['trace'] = traces[k][tag]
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
