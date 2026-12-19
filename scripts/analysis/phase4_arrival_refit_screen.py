"""Transfer the existing paired inverse-depth fits to open arrival and closed movement controls."""
from pathlib import Path
import sys

import numpy as np

import phase4_open_support_error as prior
from phase4_open_support import (run,DATA,HOME,ROOT,SLOTS,TAGS,END,OPEN,read,emit,sha,check,lock,still,dual,
                                 detector,span)
import phase4_paired_surface as original

ID = 'phase4_arrival_refit_screen_v1'
OUT = DATA/ID
PIN = '7a61618c892aa9c44a95302779726ac6037ee53b7bb59542b20b855a66fc2011'
BASE = run.study
METHODS = original.METHODS
REFERENCES = ('arrival',*TAGS[:-1])


def plan():
    p = prior.OUT
    check(sha(p/'summary.json')==PIN==sha(HOME/prior.ID/'summary.json') and
          read(p/'start.json')==prior.plan() and sha(p/'scores.json')==read(p/'summary.json')['scores']
          and read(BASE.OUT/'lock.json')==lock(BASE.OUT),'different parent data')
    files = [Path(__file__),Path(prior.__file__),Path(original.__file__),Path(original.optical.__file__),
             Path(original.images.__file__),ROOT/'scripts/learn/s1b_planes_v4.py',
             ROOT/'scripts/vision/phase4_plain_read.py']
    return dict(id=ID,prior=PIN,methods=METHODS,authority=False,qualification=False,independent_trials=0,
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Apply all existing paired surface modes at fixed rays, with identical rows and original '
        'thresholds, to both open arrivals against loading and all five prior images. No choice by '
        'slot. Keep all 34 distinct closed controls including missing observations. Count coverage, '
        'truth agreement and false normal separately on matched rows without credit for wide vetoes. '
        'Require all 12 correct open comparisons with no loss of a correct closed read and no new '
        'false normal before further study. No control transfer without new motion checks.')


def variants(a,b,pair,m):
    check(span(a,b)==m,'changed optical width')
    u,v = [r['facts']['xyz'] for r in (a,b)]
    rows = m['rows']
    fits = original.optical.measure(pair,u,v,rows,original.images.K) if rows else {}
    records = {}
    for name,xyz in original.methods(u,v,rows,fits):
        width = original.width(xyz) if xyz is not None else None
        check(width is None or width['rows']==rows,'changed row set')
        records[name] = width
    check(records['hd']==m,'changed baseline')
    return records


def observe():
    out = {}
    history = read(run.OUT/'chain/predictions.json')
    for n,q in read(prior.parent.OUT/'predictions.json').items():
        files = read(run.OUT/'lock.json')
        frames = {k:dual.image(run.OUT/n,files,k,digest)[:2]
                  for k,digest in zip((*REFERENCES,END),q['images'],strict=True)}
        h = history[n]['cycles']['2']['hold']
        event = h[END]
        current = detector.paired(event['initial_reply']['current'],event['adjacent']['reply']['current'])
        for j,k in enumerate(REFERENCES):
            a = event['initial_reply'] if j==0 else h[k]['reply']['current']
            m = q['measurements'][0] if j==0 else q['relative'][k]
            out[n+'/'+k] = dict(group=run.ID,slot=n,first=([144]+q['ticks'])[j],tick=534,
                tests=variants(a,current,(frames[k],frames[END]),m))
    observed = set()
    for g,group in read(BASE.OUT/'predictions.json').items():
        files = read(DATA/g/'lock.json')
        for n,seq in group.items():
            p = DATA/g/n
            d = read(dual.evidence(p,files,'run.json'))
            a = d['hold']['arrival']['reply']
            first = dual.image(p,files,'arrival',d['observations']['arrival']['digest'])[:2]
            for q in seq:
                ids = tuple(q['assessment']['images'])
                if ids in observed:
                    continue
                observed.add(ids)
                check(ids[0]==d['observations']['arrival']['digest'] and ids[5]==d[q['tag']]['digest']
                      and d[q['tag']]['steps']==q['tick'],'wrong control')
                current = q['tracked'].get('current')
                tests = dict.fromkeys(METHODS)
                if current and current['measurement']['rows']:
                    frame = dual.image(p,files,q['tag'],ids[5])[:2]
                    tests = variants(a,current,(first,frame),current['measurement'])
                out[g+'/'+n+'/'+q['tag']] = dict(group=g,slot=n,first=144,tick=q['tick'],tests=tests)
    check(len(observed)==34 and len(out)==46,'missing open or closed frame')
    return out


def summarize(rows):
    open_keys = [n+'/'+k for n in SLOTS for k in REFERENCES]
    check(len(rows)==46 and [k for k,v in rows.items() if v['group']==run.ID]==open_keys and
          all(list(v['grades'])==METHODS for v in rows.values()),'wrong comparison set')
    def stats(items,k):
        def good(v,key):
            return bool(v['grades'][key] and v['grades'][key]['agrees'])
        def false_normal(v,key):
            return bool(v['grades'][key] and not good(v,key) and v['tests'][key]['action']=='in_band')
        return dict(n=len(items),available=sum(x['grades'][k] is not None for x in items),
            correct=sum(good(x,k) for x in items),lost=sum(good(x,'hd') and not good(x,k) for x in items),
            false_normal=sum(false_normal(x,k) for x in items),
            new_false_normal=sum(false_normal(x,k) and not false_normal(x,'hd') for x in items))
    groups = {name:{k:stats([v for key,v in rows.items() if (key in open_keys)==opened],k)
                    for k in METHODS} for name,opened in [('open',True),('closed',False)]}
    passing = [k for k in METHODS if groups['open'][k]['correct']==12 and
               not groups['closed'][k]['lost'] and not groups['closed'][k]['new_false_normal']]
    return dict(groups=groups,passing=passing,authority=False,qualification=False,independent_trials=0)


def score(pin,cfg):
    check(read(OUT/'start.json')==cfg and sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and not (OUT/'scores.json').exists(),'different predictions')
    rows = read(OUT/'predictions.json')
    cache = {}
    for v in rows.values():
        g,n = v['group'],v['slot']
        if (g,n) not in cache:
            with np.load(dual.evidence(DATA/g/n,read(DATA/g/'lock.json'),'support.npz'),allow_pickle=False) as f:
                cache[g,n] = f['nodes']
        nodes = cache[g,n]
        v['grades'] = {k:still.material.grade(m,nodes[v['first']-1],nodes[v['tick']-1]) if m else None
                       for k,m in v['tests'].items()}
    report = summarize(rows)
    check(plan()==cfg and lock(OUT)==read(OUT/'lock.json'),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',cfg)
        pred = observe()
        check(cfg==plan(),'changed inputs')
        emit(OUT/'predictions.json',pred)
        emit(OUT/'lock.json',lock(OUT))
        print('seal',sha(OUT/'lock.json'),flush=True)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected optical seal')
        score(sys.argv[2],cfg)
