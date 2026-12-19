"""Post-seal four-factor accounting of the original and composite open-arrival errors."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

import phase4_open_support as parent
from phase4_open_support import (DATA,HOME,ROOT,run,read,sha,emit,check,SLOTS,lock,TAGS,END,dual,detector)
import phase4_exchange_error as attribution

ID = 'phase4_open_support_error_v1'
OUT = DATA/ID
PIN = '9497ac8c6c259b5af486c4769eb0df6c454a9c31458d5602f6a7c962c9cd0ac5'
BRANCHES = ('alarm','loaded',*TAGS[:-1])


def plan():
    p = parent.OUT
    check(sha(p/'summary.json')==PIN==sha(HOME/parent.ID/'summary.json') and
          read(p/'summary.json')['scores']==sha(p/'scores.json')==sha(HOME/parent.ID/'scores.json')
          and read(p/'summary.json')['lock']==sha(p/'lock.json') and read(p/'lock.json')==lock(p)
          and read(p/'start.json')==parent.plan(),'unsealed endpoint')
    paths = [Path(__file__),*(Path(m.__file__) for m in (parent,attribution,attribution.depth,
             attribution.decomposition,attribution.source))]
    return dict(id=ID,previous=PIN,post_hoc=True,authority=False,qualification=False,
        slots=list(SLOTS),branches=list(BRANCHES),labels=list(attribution.LABELS),
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Both matched arrivals. Decompose the original conflicting measurement and all '
        'six proposed relative or loaded optical measurements at their original rows. '
        'Do not modify coordinates, actions or declare an independent trial.')


def case(n,q):
    p = run.OUT
    files = read(p/'lock.json')
    d = read(dual.evidence(p/n,files,'run.json'))
    h = read(p/'chain/predictions.json')[n]['cycles']['2']['hold']
    event = h[END]
    origin = event['initial_reply']
    direct = event['supplement']['direct'] if 'supplement' in event else event['adjacent']['anchored']
    combined = detector.paired(origin['current'],event['adjacent']['reply']['current'])
    check(q['same'] and all(parent.span(origin,combined)==m for m in q['measurements'])
          and parent.span(origin,direct)==q['raw'],'different endpoints')
    with np.load(dual.evidence(p/n,files,'support.npz'),allow_pickle=False) as pack:
        nodes = pack['nodes']
    rotation,centre = attribution.depth.prior.previous.work.sensor.validate_camera(
        read(p/'registration.json')['station'])
    def account(j,a,b,m):
        actual = (nodes[[j-1,533],4:8][:,:,[1,14]]-centre)@rotation
        return attribution.analyze(attribution.landmarks(a),attribution.landmarks(b),m,actual)
    tests = dict(alarm=account(144,origin,direct,q['raw']),
                 loaded=account(144,origin,combined,q['measurements'][0]))
    for k in TAGS[:-1]:
        tests[k] = account(d[k]['steps'],h[k]['reply']['current'],combined,q['relative'][k])
    return dict(history=sha256(nodes.tobytes()).hexdigest(),tests=tests)


def summarize(rows):
    check(list(rows)==list(SLOTS),'missing case')
    for q in rows.values():
        check(list(q['tests'])==list(BRANCHES),'missing reference')
        for x in q['tests'].values():
            check(x['error']==attribution.difference(x['estimated'],x['actual'])['error']
                  and x['dominant']==max(attribution.LABELS,key=lambda k:abs(x['error'][k])),
                  'changed attribution')
    def stats(items):
        return dict(n=len(items),incorrect=sum(x['action']!=x['same']['action'] for x in items),
            largest={k:sum(x['dominant']==k for x in items) for k in attribution.LABELS},
            mean_abs_mm={k:float(np.mean([abs(x['error'][k]) for x in items])) for k in attribution.LABELS})
    groups = {k:stats([r['tests'][k] for r in rows.values()]) for k in BRANCHES[:2]}
    groups['relative'] = stats([r['tests'][k] for r in rows.values() for k in TAGS[:-1]])
    return dict(histories=len({q['history'] for q in rows.values()}),groups=groups,post_hoc=True,
                authority=False,qualification=False,independent_trials=0)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--start']:
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',cfg)
        print('seal',sha(OUT/'start.json'),flush=True)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score' and sha(OUT/'start.json')==sys.argv[2]
              and read(OUT/'start.json')==cfg and not (OUT/'scores.json').exists(),'changed protocol')
        rows = {n:case(n,q) for n,q in read(parent.OUT/'scores.json').items()}
        report = summarize(rows)
        check(cfg==plan(),'changed evidence')
        emit(OUT/'scores.json',rows)
        emit(OUT/'summary.json',dict(report,start=sys.argv[2],scores=sha(OUT/'scores.json')))
        print('seal',sha(OUT/'summary.json'),flush=True)
