"""Screen the intact reference first, then measure every shared setting on the same four pairs."""
from collections import Counter
from pathlib import Path
import sys

import phase4_wide_reference as parent
from phase4_wide_reference import ROOT,HOME,trial,read,sha,check,emit,window,host,SLOTS,TRAIN,previous
import phase4_wide_cross_worker as worker

ID = 'phase4_wide_cross_v1'
OUT = trial.DATA/ID
BASE = HOME/parent.ID
PIN = '0920a48994d5c0842fe7aef554a908b1a7501925468664f51eb10ce0ed69b829'


def registration():
    plan = parent.registration()
    report = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and report['matched']==52 and report['selection'] is None
          and read(BASE/'start.json')==plan and sha(BASE/'scores.json')==report['scores']
          and sha(BASE/'lock.json')==report['lock']==sha(parent.OUT/'lock.json')
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),predictions=sha(parent.OUT/'predictions.json')),
          'unverified first sweep')
    files = [Path(__file__),Path(parent.__file__),Path(worker.__file__),
             *(BASE/(k+'.json') for k in ('start','scores','summary','lock'))]
    sources = plan['sources'].copy()
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,sources=sources,parent=PIN,group=TRAIN,slots=SLOTS,
                references=[list(x) for x in worker.REFS],measurements=[list(x) for x in worker.MEASURE],
                design='Development only. First batch only. Pass one: evaluate each fixed reference '
                       'on all four intact optical exposures. Pass two: take the intersection of '
                       'UNCUT settings, repeat the reference exactly, then evaluate every listed '
                       'measurement separately against that same tensor. No model updates or '
                       'per-slot parameter choice. No challenge, native-window, qualification or '
                       'holdout data. No authorization, motion, timing or committed reference.',
                gates='Seal before structural comparison. Require all overlapping original tensor '
                      'measurements and repeated references identical. Verify each physical prefix. '
                      'Require all four uncut references and all four BELOW_CERT with interval '
                      'containing 3 mm, error <=0.80 mm. Among common pairs select one by most '
                      '4/4 immediate axial neighbours in the registered four-dimensional grid, '
                      'then smallest worst error, then lexicographic pair. Missing neighbours '
                      'provide no support. If no pair passes do not select. A result cannot '
                      'grant motion. It must be tested with the unchanged full history, veto, '
                      'time limits, fresh intact controls and independent new cases.',
                new_families=0,authority=False,qualification=False)


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    frames = {n:list(previous.images(TRAIN,n)[1].values()) for n in SLOTS}
    records = {n:dict(pins=list(map(host.optics.fingerprint,pair))) for n,pair in frames.items()}
    sensor = trial.sensor
    with sensor.channel(sensor.ADAPTER.v.optical.PY,Path(worker.__file__)) as ask:
        for stage in ('before','cross'):
            for n,pair in frames.items():
                record = records[n]
                result = record[stage] = ask(window.FOCAL,pair)
                check(len(set(record['pins']))==2 and record['pins']==list(map(host.optics.fingerprint,pair)),
                      'changed inputs')
                print('read',stage,n,len(result),flush=True)
    check(plan==registration(),'changed sources')
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',{s:sha(OUT/(s+'.json')) for s in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def neighbors(pair):
    ref,measurement = pair
    axes = [sorted({s[i] for s in options}) for options in (worker.REFS,worker.MEASURE) for i in (0,1)]
    values = [*ref,*measurement]
    for i,axis in enumerate(axes):
        index = axis.index(values[i])
        for j in (index-1,index+1):
            if 0<=j<len(axis):
                other = values.copy()
                other[i] = axis[j]
                yield tuple(other[:2]),tuple(other[2:])


def summary(rows):
    check(list(rows)==SLOTS,'wrong set of slots')
    admissible = []
    for name,r in rows.items():
        check(len(r['accepted'])==len(worker.REFS) and set(r['accepted'])<={'0','1'},'bad references')
        admissible.append({s for s,b in zip(worker.REFS,r['accepted'],strict=True) if b=='1'})
    common = [s for s in worker.REFS if all(s in values for values in admissible)]
    check(parent.FIXED in common and all([p['reference'] for p in r['cross']]==[list(s) for s in common]
          and r['matched']==len(worker.MEASURE)+len(worker.FACTORS) for r in rows.values()),
          'changed reference support or historical result')
    counts,passed = Counter(),{}
    for i,ref in enumerate(common):
        trials = [r['cross'][i]['events'] for r in rows.values()]
        check(all(len(t)==len(worker.MEASURE) for t in trials),'missing measurement')
        for j,setting in enumerate(worker.MEASURE):
            good = [t[j] for t in trials if parent.hit(t[j])]
            counts[len(good)] += 1
            if len(good)==4:
                passed[ref,setting] = max(abs(e['mm']-3.) for e in good)
    def order(pair):
        return (-sum(n in passed for n in neighbors(pair)),passed[pair],pair)
    selected = min(passed,key=order,default=None)
    return dict(matched=sum(r['matched'] for r in rows.values()),admissible=list(map(len,admissible)),
                shared=[list(s) for s in common],pairs=sum(counts.values()),
                histogram={str(i):counts[i] for i in range(5)},eligible=len(passed),
                selection=[list(s) for s in selected] if selected else None,
                neighbors=-order(selected)[0] if selected else 0,
                max_error_mm=passed.get(selected),new_families=0,qualification=False,authority=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {s:sha(OUT/(s+'.json')) for s in ('start','predictions')}
          and registration()==read(OUT/'start.json'),'unsealed replay')
    data = read(OUT/'predictions.json')
    baseline = read(parent.OUT/'predictions.json')
    actual = read(HOME/TRAIN/'audit/scores.json')
    check(list(data)==SLOTS,'wrong cases')
    common = worker.shared([row['before'] for row in data.values()])
    rows = {}
    for n,record in data.items():
        proof = actual[n]
        check(proof['bite']['passed'] and proof['bite']['exact_three'] and proof['second']['matched']
              and proof['second']['prefix']==3,'unverified cut')
        _,frames = previous.images(TRAIN,n)
        check(record['pins']==baseline[n]['pins']==list(map(host.optics.fingerprint,frames.values())),
              'different frames')
        entries = dict(zip(worker.REFS,record['before'],strict=True))
        old = baseline[n]['values']
        before = dict(zip(parent.worker.FACTORS,(item['before'] for item in old),strict=True))
        after = dict(zip(parent.SETTINGS,old[0]['after'],strict=True))
        matches = 0
        for ref,event in entries.items():
            parent.verify(event,frames['pair'],ref)
            if ref in before:
                check(event==before[ref],'different reference')
                matches += 1
        cross = []
        for ref,point in zip(common,record['cross'],strict=True):
            check(point['before']==entries[ref] and entries[ref]['status']=='UNCUT','reference changed')
            events = []
            for s,e in zip(worker.MEASURE,point['after'],strict=True):
                parent.verify(e,frames['second'],s)
                if ref==parent.FIXED:
                    check(e==after[s],'different repeated measurement')
                    matches += 1
                events.append({k:e[k] for k in parent.FIELDS})
            cross.append(dict(reference=list(ref),events=events))
        rows[n] = dict(accepted=''.join('1' if e['status']=='UNCUT' else '0' for e in record['before']),
                       matched=matches,cross=cross)
    report = summary(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
