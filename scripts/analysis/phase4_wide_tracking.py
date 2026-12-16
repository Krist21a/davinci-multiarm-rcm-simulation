"""Test whether independent localizer crops explain first-stroke correspondence loss. Offline only."""
from pathlib import Path
from statistics import median
import sys

import score_phase4_wide_cross as correction
from phase4_wide_cross import ROOT,HOME,trial,read,sha,check,emit,window,host,SLOTS,TRAIN,previous,parent
import phase4_wide_tracking_worker as worker

study = correction.study
ID = 'phase4_wide_tracking_v1'
OUT = trial.DATA/ID
BASE = HOME/study.ID
PIN = '3a23fbf7ea42baa281043284b42a8812ead494319deeec88c35fc8b926c5f6c3'
GATES = ('visible','cycle','banks','depth')
MODES = worker.MODES
REFS = worker.REFS
MEASURE = worker.MEASURE


def registration():
    plan = study.registration()
    report = read(BASE/'summary.json')
    fix = read(BASE/'score-source.json')
    check(sha(BASE/'summary.json')==PIN and sha(BASE/'scores.json')==report['scores']
          and read(BASE/'start.json')==plan and fix==correction.correction()
          and report['lock']==correction.PIN==sha(BASE/'lock.json')==sha(study.OUT/'lock.json')
          and report['eligible']==0 and report['pairs']==2376
          and all(list(x) in report['shared'] for x in REFS),'unbound cross study')
    files = [Path(__file__),Path(study.__file__),Path(correction.__file__),Path(worker.__file__),
             *(BASE/(k+'.json') for k in ('start','summary','lock','scores','score-source'))]
    sources = plan['sources'].copy()
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,sources=sources,parent=PIN,group=TRAIN,slots=SLOTS,
                references=[list(s) for s in REFS],measurements=[list(s) for s in MEASURE],
                modes=list(MODES),gates=list(GATES),
                design='Post hoc mechanism test on the same first four development cases only. No '
                       'qualification, timing claims, native window trials, holdout, model update, '
                       'reference commit or actuation. Use the original reference, the only reference '
                       'with any hits in slot 2, and the one with most three-slot hits. Retain all 108 '
                       'measurement settings per reference. Reproduce each original decision and '
                       'bilateral flags exactly. Using the same observed reference and current pixels, '
                       'compare native localization to two ablations in an isolated process. Use the '
                       'reference or the current 128 px tile for both branches at the same stationary '
                       'camera. No padding, synthetic pixels, registration to truth or per-slot choice. '
                       'Neither ablation may issue a control credential.',
                criteria='For all prior 2376 combinations count cumulative support through each of '
                         'four tests: at least three bilateral stations including index zero or one. '
                         'Report the failure stage of slot 2 where the other three hit together. '
                         'For the new paired ablation verify original output and crop identity, count '
                         'out-of-window correspondences and in-window cycle violations separately, '
                         'and report the number of complete four-slot hits by mode. Same detached '
                         'hit definition as before. Fail closed on any unexpected evidence.',
                new_families=0,qualification=False,authority=False)


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    records = {}
    sensor = trial.sensor
    with sensor.channel(sensor.ADAPTER.v.optical.PY,Path(worker.__file__)) as ask:
        for n in SLOTS:
            _,frames = previous.images(TRAIN,n)
            pair = list(frames.values())
            pins = list(map(host.optics.fingerprint,pair))
            values = ask(window.FOCAL,pair)
            check(pins==list(map(host.optics.fingerprint,pair)) and len(set(pins))==2,'changed frames')
            records[n] = dict(pins=pins,values=values)
            print('read',n,flush=True)
    check(plan==registration(),'changed inputs')
    emit(OUT/'predictions.json',records)
    emit(OUT/'lock.json',{s:sha(OUT/(s+'.json')) for s in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def stages(event):
    visible = [True]*6
    k = 0
    for bits in event['flags'][:4]:
        check(set(bits)<={'0','1'},'invalid station mask')
        visible = [v and b=='1' for v,b in zip(visible,bits,strict=True)]
        if sum(visible)<3 or not any(visible[:2]):
            break
        k += 1
    check((k<4)==(event['reason']=='missing_bilateral_entry_or_scale'),'wrong failure stage')
    return k


def prior_summary(records):
    order = [e for point in records[SLOTS[0]]['cross'] for e in point['after']]
    rows = [[e for point in records[n]['cross'] for e in point['after']] for n in SLOTS]
    check(len(order)==2376,'wrong combinations')
    progress = [list(map(stages,row)) for row in rows]
    hits = [list(map(parent.hit,row)) for row in rows]
    near = [i for i,events in enumerate(zip(*hits,strict=True)) if sum(events)==3]
    check(len(near)==129 and all(not hits[1][i] for i in near),'different three-hit set')
    def counts(row):
        return [sum(value>=j for value in row) for j in range(1,5)]
    return dict(support=list(map(counts,progress)),hits=list(map(sum,hits)),near=len(near),
                slot2=counts([progress[1][i] for i in near]))


def compare(x,y,native,before):
    check(list(x)==list(MODES) and x['native']['event']==native,'different original read')
    a,b = x['native']['origins']
    check(a==before['origins'][0]==before['origins'][1] and all(type(v) is int and 0<=v<=384
          for v in a+b) and x['reference']['origins']==[a,a] and x['current']['origins']==[b,b],
          'wrong tile')
    check(a!=b or x['reference']==x['current']==x['native'],'identical tile changed')
    values = []
    for m in MODES:
        r = x[m]
        e = r['event']
        check(e['setting']==list(y) and e['digest']==native['digest']
              and 0<=r['outside']<=12-r['consistent']<=12,'inconsistent observation')
        values.append([stages(e),r['outside'],r['consistent'],int(parent.hit(e))])
    return [*a,*b,*values]


def details(rows,i):
    data = [r[4+i] for r in rows]
    return dict(reads=len(rows),supported=sum(s==4 for s,o,c,h in data),hits=sum(h for s,o,c,h in data),
                outside=sum(o for s,o,c,h in data),cycle_failed=sum(12-o-c for s,o,c,h in data),
                consistent=sum(c for s,o,c,h in data))


def summary(rows):
    count = len(REFS)*len(MEASURE)
    check(list(rows)==SLOTS and all(len(v)==count for v in rows.values()),'lost measurements')
    result = {}
    for name,grid in rows.items():
        check(all(len(r)==7 and all(type(x) is int and 0<=x<=384 for x in r[:4])
              and all(0<=s<=4 and 0<=o<=12-c<=12 and h in (0,1) and (not h or s==4)
                      for s,o,c,h in r[4:]) and (r[:2]!=r[2:4] or r[4]==r[5]==r[6])
              for r in grid),'invalid ablation')
        shift = [max(abs(a-c),abs(b-d)) for a,b,c,d,*_ in grid]
        result[name] = dict(median_shift=median(shift),max_shift=max(shift),same=shift.count(0),
                            modes={m:details(grid,i) for i,m in enumerate(MODES)})
    common = {m:sum(all(r[4+i][-1] for r in subset) for subset in zip(*rows.values(),strict=True))
              for i,m in enumerate(MODES)}
    return dict(matched=count*4,slots=result,complete=common,new_families=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {s:sha(OUT/(s+'.json')) for s in ('start','predictions')}
          and registration()==read(OUT/'start.json'),'changed experiment')
    raw,base = read(OUT/'predictions.json'),read(study.OUT/'predictions.json')
    check(list(raw)==list(base)==SLOTS,'different batch')
    rows = {}
    for n,record in raw.items():
        check(record['pins']==base[n]['pins'],'different images')
        original = {tuple(t['before']['setting']):t for t in base[n]['cross']}
        grid = rows[n] = []
        for ref,test in zip(REFS,record['values'],strict=True):
            before = test['before']
            check(before['event']==original[ref]['before'],'reference changed')
            for s,point,expected in zip(MEASURE,test['after'],original[ref]['after'],strict=True):
                grid.append(compare(point,s,expected,before))
    result = summary(rows)
    evidence = prior_summary(base)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,historical=evidence,lock=pin,scores=sha(OUT/'scores.json')))
    print(evidence,result['complete'],result['slots'][SLOTS[1]],flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
