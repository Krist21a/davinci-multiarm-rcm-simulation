"""Retrospective leave-one-series-out audit of global displacement uncertainty."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','build')]
import phase4_global_change_audit as source
from phase4_global_change_audit import ROOT,HOME,DATA,read,sha,emit,check,lock,SLOTS,GROUPS,NEW,CLASSES
import phase4_global_uncertainty as eye

ID = 'phase4_global_uncertainty_v1'
OUT = DATA/ID
PARENT = HOME/source.ID
PIN = '93a608f3177c5b1103b85d6373dd95c678ab0e90b2fb2c5bb47bd1a2246fdcb6'


def plan():
    s = read(PARENT/'summary.json')
    check(sha(PARENT/'summary.json')==PIN and sha(PARENT/'scores.json')==s['scores']
          and sha(PARENT/'lock.json')==s['lock'] and sha(PARENT/'third/lock.json')==s['third']
          and not s['authority'] and s['total']['comparisons']==104,'different source study')
    paths = [Path(__file__),Path(eye.__file__),Path(source.__file__),ROOT/'scripts/vision/phase4_left_motion.py']
    return dict(id=ID,parent=PIN,scores=s['scores'],methods=list(eye.METHODS),sources=list(eye.SOURCES),
        inputs={k.relative_to(ROOT).as_posix():sha(k) for k in paths},groups=[*GROUPS,NEW],slots=list(SLOTS),
        design='Retrospective after seeing both errors. No prospective claim. Hold one historical series out '
        'at a time. Exclude exact shared material triplets and whole paired inputs for calibration. Never '
        'calibrate on the third-park series. For each sensor pair take the largest absolute full-width '
        'change residual over remaining historical groups, without fitted offsets, label selection or '
        'quantile tuning. Unanimity of both interval endpoints at the existing 0.12 mm boundary is required. '
        'Only if the HD estimate is missing, also test two agreeing wide intervals as a motion hint only. '
        'Abstain on conflict. Flag false quiet, opposite, false motion, interval misses, missing, conditional '
        'accuracy and resolved trajectories. Include repeated states, report separate historical and '
        'third-park metrics. Keep for further evaluation only if the combined method resolves more than '
        'the interval method with no errors in any series and retains both inward and outward readings. '
        'No control use, certainty guarantee, slip identification, tracking fallback or qualification.')


def cases(rows):
    for name,row in rows.items():
        for j,f in enumerate(row['frames']):
            # Exact pair identity includes both initial views, the current views and the loaded anchor.
            ids = tuple(row['images'][:3]+row['images'][3+2*j:5+2*j])
            check(len(ids)==5 and len(set(ids))==5,'missing paired imagery')
            yield name,f,ids


def calibration(rows,held):
    excluded = list(cases(rows[held]))
    reject = {x['history'] for _,x,_ in excluded}
    images = {p for _,_,p in excluded}
    train = [k for k in GROUPS if k!=held]
    all_cases = [t for k in train for t in cases(rows[k])]
    kept = [(x,p) for _,x,p in all_cases if x['history'] not in reject and p not in images]
    check(len(train)>=6 and NEW not in train and held not in train and kept,'invalid partition')
    samples = {}
    for m in eye.SOURCES:
        errors = [abs(x['results'][m]['mm']-x['relative']['full']['mm']) for x,_ in kept
                  if x['results'][m]['mm'] is not None]
        check(errors and np.isfinite(errors).all(),'no valid residuals')
        samples[m] = dict(usable=len(errors),max_mm=max(errors))
    return dict(train=train,excluded=len(all_cases)-len(kept),count=len(kept),samples=samples,
                unique=len({x['history'] for x,_ in kept}))


def prediction(rows,held):
    fit = calibration(rows,held)
    radii = {k:v['max_mm'] for k,v in fit['samples'].items()}
    records = {name:[] for name in SLOTS}
    for name,x,ids in cases(rows[held]):
        numbers = {k:x['results'][k]['mm'] for k in eye.SOURCES}
        out = eye.screen(numbers,radii)
        records[name].append(dict(out,images=list(ids),tick=x['tick']))
    return dict(calibration=fit,records=records)


def predict():
    setup = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',setup)
    rows = read(PARENT/'scores.json')
    check(list(rows)==setup['groups'] and all(list(g)==list(SLOTS) for g in rows.values()),'wrong cohorts')
    results = {k:prediction(rows,k) for k in rows}
    check(setup==plan(),'changed evidence')
    emit(OUT/'predictions.json',results)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(rows,pred):
    check(list(rows)==list(pred)==[*GROUPS,NEW],'different batch')
    result = {}
    for batch,data in pred.items():
        check(data==prediction(rows,batch),'different prediction or training partition')
        table = {}
        for k,items in data['records'].items():
            seq = table[k] = []
            for entry,x in zip(items,rows[batch][k]['frames'],strict=True):
                truth = x['relative']['full']
                check(not entry['authority'] and entry['tick']==x['tick']
                      and entry['labels']['direct']==x['results'][eye.PRIMARY]['state'],'different baseline')
                seq.append(dict(entry,history=x['history'],reference=CLASSES[truth['action']],mm=truth['mm'],
                                loaded=CLASSES[x['absolute']['full']['action']]))
        result[batch] = dict(records=table,calibration=data['calibration'])
    return result


def stats(groups):
    traces = [v for g in groups for v in g['records'].values()]
    frames = [x for seq in traces for x in seq]
    methods = {}
    for m in eye.METHODS:
        paired = [(x['labels'][m],x['reference']) for x in frames]
        good = sum(a==b for a,b in paired)
        missing = sum(a==eye.UNKNOWN for a,b in paired)
        n = len(frames)-missing
        methods[m] = dict(correct=good,resolved=n,unknown=missing,wrong=n-good,
            conditional=good/n if n else None,fully_correct=sum(
                bool(seq) and all(x['labels'][m]==x['reference'] for x in seq) for seq in traces),
            false_quiet=sum(a=='quiet' and b!='quiet' for a,b in paired),
            false_motion=sum(b=='quiet' and a in ('inward','outward') for a,b in paired),
            opposite=sum({a,b}=={'inward','outward'} for a,b in paired),
            loaded_wrong=sum(x['labels'][m] not in (x['loaded'],eye.UNKNOWN) for x in frames),
            counts={s:[sum(a==b==s for a,b in paired),sum(b==s for _,b in paired)] for s in CLASSES.values()})
    intervals = {}
    for k in eye.SOURCES:
        pairs = [(r,x['mm']) for x in frames if (r:=x['ranges'][k]['bounds']) is not None]
        intervals[k] = dict(usable=len(pairs),miss=sum(not lo<=mm<=hi for (lo,hi),mm in pairs))
    return dict(trajectories=len(traces),frames=len(frames),unique=len({x['history'] for x in frames}),
                intervals=intervals,methods=methods)


def summarize(scores):
    check(list(scores)==[*GROUPS,NEW] and all(list(v['records'])==list(SLOTS) for v in scores.values()),
          'incomplete cohorts')
    groups = {k:stats([v]) for k,v in scores.items()}
    total = stats(scores.values())
    combined = total['methods']['combined']
    candidate = combined['resolved']>total['methods']['interval']['resolved'] and not combined['wrong'] and all(
        combined['counts'][s][0]>0 for s in ('inward','outward'))
    return dict(groups=groups,history=stats([scores[k] for k in GROUPS]),total=total,
        further_evaluation=candidate,prospective=False,authority=False,qualification=False,autonomous_completions=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json') and plan()==read(OUT/'start.json')
          and not (OUT/'scores.json').exists(),'unsealed comparisons')
    rows = grade(read(PARENT/'scores.json'),read(OUT/'predictions.json'))
    stats = summarize(rows)
    check(lock(OUT)==read(OUT/'lock.json') and plan()==read(OUT/'start.json'),'different evidence')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict',action='store_true')
    mode.add_argument('--score')
    args = parser.parse_args()
    if args.predict:
        predict()
    else:
        score(args.score)
