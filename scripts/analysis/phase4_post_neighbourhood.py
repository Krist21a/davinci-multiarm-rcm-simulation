"""Measure the availability of original front depths within a fixed tracking pixel. No motion."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_post_visibility as parent
from phase4_post_visibility import (GROUPS,CHANNELS,CONTROL,DATA,HOME,ROOT,read,emit,sha,check,
                                    dual,tracking,lock,END,POST)
import phase4_return_wall as wall

ID = 'phase4_post_neighbourhood_v1'
OUT = DATA/ID
PIN = 'a1a854a5ba8d27d232ad4efd9c713b578cf491093c2a8c748f15a8b5a098c13e'
SCALE = tracking.K[:2]/wall.K[:2]
REFS = CHANNELS[:2]


def plan():
    source = parent.OUT
    check(sha(source/'summary.json')==PIN==sha(HOME/parent.ID/'summary.json') and
          read(source/'summary.json')['scores']==sha(source/'scores.json')==sha(HOME/parent.ID/'scores.json')
          and read(source/'summary.json')['lock']==sha(source/'lock.json')
          and read(source/'lock.json')==lock(source) and read(source/'start.json')==parent.plan(),
          'unverified return images')
    paths = [Path(__file__),*(Path(m.__file__) for m in (parent,dual,tracking,tracking.local,wall))]
    return dict(id=ID,parent=PIN,scale=SCALE.tolist(),authority=False,qualification=False,independent_trials=0,
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Freeze a local visibility test on exactly the same returns. Keep every observed row; '
        'never invent a fourth row at open arrival. Test the exact subpixel position and every native '
        'integer pixel centre in a one-tracker-pixel disc at each original outer ray. Retain only '
        'candidates with front depth freshly fitted in both exposures at the same optical position, '
        'with the original inner ray also valid. No reference selection. Count availability only. '
        'Report false quiet if availability alone were mistaken for normal loaded lateral spans. '
        'No depth substitution, tissue identity, new cutoff, actuator or controller use.')


def positions(p):
    centre = np.asarray(p,float)
    check(centre.shape==(2,) and np.isfinite(centre).all(),'invalid centre')
    lo = np.ceil(centre-SCALE).astype(int)
    hi = np.floor(centre+SCALE).astype(int)
    candidates = [(0.,centre.tolist())]
    for i in range(lo[0],hi[0]+1):
        for j in range(lo[1],hi[1]+1):
            distance = float(np.linalg.norm((np.array([i,j])-centre)/SCALE))
            if 0.<distance<=1.:
                candidates.append((distance,[i,j]))
    return sorted(candidates)


def row(source,now,outer,inner):
    def valid(point):
        return all(tracking.local.lift(f[:2],point,tracking.K) is not None for f in (source,now))
    if min(outer[2],inner[2])<=0.:
        return None
    ok = valid(tracking.project(inner))
    grid = positions(tracking.project(outer))
    passed = [(z,p) for z,p in grid if valid(np.asarray(p))]
    return dict(inner=ok,exact=bool(passed and passed[0][0]==0.),count=len(grid),supported=len(passed),
                nearest=passed[0][0] if passed else None)


def observe(g,n,v):
    folder = DATA/g/n
    files = read(folder.parent/'lock.json')
    ids = v['images']
    after = dual.image(folder,files,POST,ids[2])
    tests = {}
    for i,tag in enumerate(('arrival',END)):
        ref = v['rays'][REFS[i]]
        before = dual.image(folder,files,tag,ids[i])
        values = tests[REFS[i]] = []
        for irow,(x,y) in enumerate(np.array(ref['xyz'])):
            test = row(before,after,x,y)
            if test is not None:
                a,b = [ref[k][irow] for k in ('before','after')]
                check(test['inner']==(a[1]['depth'] and b[1]['depth'])
                      and test['exact']==(a[0]['depth'] and b[0]['depth']),'changed source observation')
            values.append(test)
    return dict(images=ids,tests=tests,authority=False)


def predict(cfg):
    source = read(parent.OUT/'predictions.json')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    values = {g:{n:observe(g,n,v) for n,v in group.items()} for g,group in source.items()}
    check(plan()==cfg,'changed images')
    emit(OUT/'predictions.json',values)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(data,prior):
    check(list(data)==list(prior)==list(GROUPS),'missing comparison')
    groups = {}
    for g,records in data.items():
        check(list(records)==list(prior[g])==list(GROUPS[g]),'different returns')
        out = groups[g] = {}
        for n,item in records.items():
            baseline = prior[g][n]
            check(item['images']==baseline['images'] and not item['authority']
                  and list(item['tests'])==list(REFS),'unbound measurements')
            normal = all(x['action']=='in_band' for x in baseline['loaded'].values())
            matches = {}
            for k,tests in item['tests'].items():
                ref = baseline['rays'][k]
                check(len(tests)==4 and [i for i,x in enumerate(tests,4) if x is not None]==ref['rows'],
                      'included missing row')
                for i,q in enumerate(tests):
                    if q is None:
                        continue
                    a,b = [ref[t][i] for t in ('before','after')]
                    distance = q['nearest']
                    check(q['inner']==(a[1]['depth'] and b[1]['depth']) and
                          q['exact']==(a[0]['depth'] and b[0]['depth'])==(distance==0.) and
                          0<=q['supported']<=q['count'] and q['count']>0 and
                          (q['supported']>0)==(distance is not None) and
                          (distance is None or 0.<=distance<=1.),'invalid optical support')
                matches[k] = [i for i,q in enumerate(tests,4) if q and q['inner'] and q['supported']]
            both = sorted(set(matches[REFS[0]]) & set(matches[REFS[1]]))
            out[n] = dict(normal=normal,rows=matches,common=both,
                          available=len(both)>=3,unsafe_if_used=not normal and len(both)>=3)
    return dict(groups=groups,authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unverified inputs or repeated grading')
    rows = read(OUT/'predictions.json')
    report = summarize(rows,read(parent.OUT/'scores.json'))
    check(cfg==plan() and read(OUT/'lock.json')==lock(OUT),'changed observations')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --score and prediction seal')
        score(cfg,sys.argv[2])
