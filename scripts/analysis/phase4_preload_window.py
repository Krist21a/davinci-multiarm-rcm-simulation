"""Estimate initial-reader sensitivity to pixel-scale crop changes with held cut controls."""
from pathlib import Path
import sys

import phase4_preload_reference as base
from phase4_preload_reference import ROOT,HOME,DATA,SLOTS,KEYS,read,sha,check,emit,lock,sensor,WINDOW
from phase4_entry_interpolation import image,VISITS
from phase4_preload_window_worker import OFFSETS

ID = 'phase4_preload_window_v1'
OUT = DATA/ID
WORKER = ROOT/'scripts/learn/phase4_preload_window_worker.py'
PIN = '25e3e573824d98836ab3dad6fc2c46ac8e5442c25334609b68f05b34e70d67ab'
SOURCE = HOME/base.ID
CASES = [k+'/'+v for k in KEYS for v in (VISITS if k.split('/')[0]==next(iter(base.GROUPS)) else ['pair'])]


def plan():
    record = read(SOURCE/'summary.json')
    check(sha(SOURCE/'summary.json')==PIN and read(SOURCE/'start.json')==base.plan()
          and record==dict(base.summarize(read(SOURCE/'scores.json')),
              scores=sha(SOURCE/'scores.json'),lock=sha(SOURCE/'lock.json'))
          and len(CASES)==len(set(CASES))==24 and OFFSETS[4]==(0,0),'changed comparison')
    files = [Path(__file__),WORKER,Path(base.__file__),ROOT/'scripts/analysis/phase4_entry_interpolation.py']
    files.extend(SOURCE/(n+'.json') for n in ('summary','scores','start','lock'))
    return dict(id=ID,cases=CASES,source=PIN,offsets=[list(o) for o in OFFSETS],
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Development sensitivity only. Hold the original registration and every pixel fixed. '
               'Run the nine integer origins within one pixel on each axis, including original, on '
               'all 8 intact views and the 16 available post-cut views as negative controls. Require '
               'identical centre station histories and outcomes for all intact views. Count original, '
               'any, strict majority and unanimous intact decisions. Also count first three stations '
               'jointly valid. Never pick a successful offset, average a pose or grant an action. '
               'Nine results from one view remain one exposure. No post-cut views of the new preload.')


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    pending,rows = [],{}
    with sensor.channel(sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        for name in CASES:
            key,tag = name.rsplit('/',1)
            data,digest = image(*base.history(key),tag)
            row = rows[name] = dict(digest=digest,values=[])
            for offset in OFFSETS:
                pending.append((row,data))
                if len(pending)==2:
                    result = ask(WINDOW.FOCAL,[p for _,p in pending])
                    for (item,_),value in zip(pending,result,strict=True):
                        item['values'].append(value)
                    pending.clear()
    check(not pending and spec==plan(),'incomplete optical study')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(name,row,control):
    key,tag = name.rsplit('/',1)
    group,slot = key.split('/')
    items = row['values']
    check(len(items)==9 and len(row['digest'])==64,'incomplete response')
    centre = items[4]
    if tag=='pair':
        prior = control[key]
        check(prior['digest']==row['digest'] and all(v==prior[k] for k,v in centre.items())
              and set(centre)=={'origin','reason','stations','uncut'},'changed intact centre')
    else:
        record = read(HOME/group/'resume/scores.json')[slot]
        j = VISITS.index(tag)
        event = record['damage']['events'][j-1]
        check(record['verified'] and event['passed'] and event['exact'] and event['target']==2*j+1,
              'wrong negative label')
    x,y = centre['origin']
    accepted,available = [],[]
    for (dx,dy),item in zip(OFFSETS,items,strict=True):
        check(item['origin']==[x+dx,y+dy] and type(item['uncut']) is bool,'changed crop')
        base.explain(item['stations'])
        available.append(all(s['valid'] for s in item['stations'][:3]))
        check(not item['uncut'] or available[-1],'missing intact support')
        accepted.append(item['uncut'])
    return dict(digest=row['digest'],origin=[x,y],accepted=accepted,available=available,
                valid=sum(available),intact=sum(accepted))


def summarize(rows):
    check(list(rows)==CASES and len(set(v['digest'] for v in rows.values()))==len(CASES),'changed cases')
    counts = {}
    for name,row in rows.items():
        group,slot,tag = name.split('/')
        label = group if tag=='pair' else 'post_cut'
        v = counts.setdefault(label,dict(n=0,original=0,any=0,majority=0,all=0,flipped=0))
        check(len(row['accepted'])==len(row['available'])==9 and row['intact']==sum(row['accepted'])
              and row['valid']==sum(row['available']) and all(type(a) is type(b) is bool and (not a or b)
              for a,b in zip(row['accepted'],row['available'],strict=True)),'invalid sensitivity result')
        n = row['intact']
        v['n'] += 1
        v['original'] += int(row['accepted'][4])
        v['any'] += int(n>0)
        v['majority'] += int(n>=5)
        v['all'] += int(n==9)
        v['flipped'] += int(0<n<9)
    return dict(groups=counts,images=len(rows),calls=9*len(rows),authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'unsealed measurements')
    control = read(SOURCE/'scores.json')
    rows = {k:grade(k,v,control) for k,v in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,'seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction receipt')
        score(sys.argv[2])
