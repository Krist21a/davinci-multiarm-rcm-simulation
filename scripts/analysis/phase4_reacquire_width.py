"""Retrospective transfer of existing full-field estimators to the first recovered pair."""
from pathlib import Path
import sys
import numpy as np

import phase4_reacquire_audit as archive
from phase4_reacquire_audit import (trial,task,ROOT,HOME,DATA,SLOTS,read,sha,check,lock,emit,BEFORE)
from phase4_direction_pair_audit import source,separation,vision
from phase4_bilateral_warning_audit import warning,fixed,ID as CALIBRATION

ID = 'phase4_reacquire_width_v1'
OUT = DATA/ID
AUDIT = HOME/trial.ID/'audit'
PIN = 'fe01c62a3eab5129d188a2645c1d25a71d9477d8d2aa61a9aae39141b677c005'
TIMES = [353,414,415,483,484]
SOURCES = vision.interval.SOURCES
METHODS = (*SOURCES,'interval','causal')
LABELS = ('inward','outward','quiet','unresolved')


def plan(pin):
    old = read(HOME/CALIBRATION/'start.json')
    report = read(AUDIT/'summary.json')
    cfg = read(AUDIT/'start.json')
    check(pin==PIN==sha(AUDIT/'summary.json')==sha(trial.REPORT/'summary.json') and
          sha(AUDIT/'lock.json')==report['lock']==sha(trial.REPORT/'lock.json') and
          report['verified']==4 and cfg==archive.plan(cfg['physical']) and
          old['radii']==fixed.RADII and old['limits']==fixed.LIMITS,'unverified paired exposures')
    paths = [Path(__file__),HOME/CALIBRATION/'start.json',*(Path(m.__file__) for m in
             (separation,separation.prior,separation.eye,separation.eye.shaft,separation.eye.jaw,
              separation.material,vision,vision.interval,warning,fixed)),
             ROOT/'scripts/vision/phase4_approach_interval_reader.py']
    return dict(id=ID,physical=cfg['physical'],audit=pin,optical=report['lock'],methods=list(METHODS),
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                radii=old['radii'],limits=old['limits'],ticks=TIMES,authority=False,
                qualification=False,independent_trials=0,
                design='Exploratory transfer after seeing the local support errors. Reuse three frozen '
                'image channels, unchanged empirical intervals and signed return rule. Anchor all at '
                'the second park. Reproduce the earlier two observations, then estimate the first two '
                'post-recovery views. Require two matching votes. No thresholds fitted or releases. '
                'Score full loaded material width separately from actual grasper separation. Count '
                'new silent errors and every abstention, including those retained with both local vetoes.')


def decisions(ids,channels,cfg):
    check(len(set(ids))==len(ids)==11 and len(channels)==4 and
          cfg['radii']==fixed.RADII and cfg['limits']==fixed.LIMITS,'stale source or recalibration')
    stream = [(ids[3+2*i:5+2*i],warning.measure(c)) for i,c in enumerate(channels)]
    causal = vision.causal(stream,cfg['radii'],cfg['limits'])
    result = []
    for (_,x),candidate in zip(stream,causal,strict=True):
        it = vision.interval.screen(x,cfg['radii'])
        votes = {k:vision.interval.direction(v) for k,v in x.items()}
        votes.update(interval=it['labels']['combined'],causal=candidate['label'])
        check(not it['authority'] and all(v in LABELS for v in votes.values()),'unknown channel')
        result.append(dict(votes=votes,interval=it,causal=candidate))
    a,b = (x['votes'] for x in result[-2:])
    return dict(frames=result,votes={k:a[k] if a[k]==b[k] else 'unresolved' for k in METHODS},
                authority=False)


def predict(pin):
    cfg = plan(pin)
    files = read(trial.OUT/'lock.json')
    frozen = read(trial.REPORT/'predictions.json')
    prior = read(BEFORE.REPORT/'predictions.json')
    pairs = [['second_park','split_wide_0']]+[['recovery_'+str(j),'split_wide_'+str(j+1)] for j in range(4)]
    rows = {}
    for n in SLOTS:
        with source(trial.OUT/n,files):
            x = separation.observe(trial.ID,n,dict(pairs=pairs,unpaired=[]))
        ids = x['images']
        check(x['ticks']==TIMES and not x['authority'] and ids==frozen[n]['paired'] and
              all(z['missing']==4 for z in x['observations']),'missing synchronized masking control')
        channels = [{k:z['results'][k] for k in SOURCES} for z in x['observations']]
        check(channels[:2]==[s['channels'] for s in prior[n]['samples']],'unmatched prerecovery measurements')
        rows[n] = dict(ids=ids,channels=channels,forecast=decisions(ids,channels,cfg),
                       ms=[z['ms'] for z in x['observations']])
        print(n,'read',flush=True)
    check(not OUT.exists() and cfg==plan(pin),'altered inputs or reused forecast')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def truth(n,raw,row,files):
    p = trial.OUT/n/'support.npz'
    check(row['verified'] and raw['ids']==row['observation']['paired'] and
          sha(p)==files[n+'/support.npz'],'invalid paired comparison')
    with np.load(p,allow_pickle=False) as z:
        x,tcp,u = (z[k] for k in ('nodes','tcp','u'))
    frames = []
    for t in TIMES[-2:]:
        displacement = 1000.*((tcp[t-1,:,:,3]-tcp[352,:,:,3])@u)*[1.,-1.]
        actual = separation.material.spans(x[143],x[t-1])
        check(actual==row['spans'][str(t)],'different physical width')
        full = actual['full']
        label = separation.CLASSES[full['action']]
        frames.append(dict(hands_mm=float(sum(displacement)),full_mm=full['mm'],state=label,
                           normal=all(v['action']=='in_band' for v in actual.values())))
    check(frames[0]['state']==frames[1]['state'],'mixed material state')
    return dict(observation=raw,reference=frames,local=row['observation']['observed'][0]['normal'])


def summarize(rows,cfg):
    check(list(rows)==list(SLOTS) and cfg['ticks']==TIMES and cfg['methods']==list(METHODS)
          and not cfg['authority'] and not cfg['qualification'],'changed design')
    stats = {m:dict(correct=0,wrong=0,abstain=0,false_quiet=0,with_local=0,unsafe_with_local=0) for m in METHODS}
    errors = {k:dict(hands_mm=[],full_mm=[]) for k in SOURCES}
    ms = []
    for r in rows.values():
        x = r['observation']
        check(x['forecast']==decisions(x['ids'],x['channels'],cfg),'altered decision')
        a,b = r['reference']
        check(a['state']==b['state'] and all(s['state']==vision.interval.direction(s['full_mm'])
              for s in (a,b)),'wrong material label')
        normal = a['normal'] and b['normal']
        for key,vote in x['forecast']['votes'].items():
            s = stats[key]
            s['abstain' if vote=='unresolved' else 'correct' if vote==a['state'] else 'wrong'] += 1
            s['false_quiet'] += int(vote=='quiet' and a['state']!='quiet')
            s['with_local'] += int(vote=='quiet' and r['local'])
            s['unsafe_with_local'] += int(vote=='quiet' and r['local'] and not normal)
        for c,y in zip(x['channels'][-2:],(a,b),strict=True):
            for k,v in warning.measure(c).items():
                if v is not None:
                    for name,values in errors[k].items():
                        values.append(abs(v-y[name]))
        ms.extend(x['ms'][-2:])
    return dict(cases=len(rows),frames=len(ms),within_200_ms=sum(t<=200. for t in ms),methods=stats,
                observed={k:len(v['hands_mm']) for k,v in errors.items()},
                mae={k:{a:sum(b)/len(b) if b else None for a,b in e.items()} for k,e in errors.items()},
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = read(OUT/'start.json')
    def verify():
        check(cfg==plan(cfg['audit']) and sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
              and sha(AUDIT/'scores.json')==read(AUDIT/'summary.json')['scores'] and
              not (OUT/'scores.json').exists(),'different or reused predictions')
    verify()
    raw = read(OUT/'predictions.json')
    audit = read(AUDIT/'scores.json')
    files = read(trial.OUT/'lock.json')
    rows = {n:truth(n,raw[n],audit[n],files) for n in SLOTS}
    summary = summarize(rows,cfg)
    verify()
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print(summary,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply a seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
