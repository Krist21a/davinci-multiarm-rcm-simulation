"""Out-of-cohort third-park aperture check on unilateral and bilateral outward fixtures."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_return_aperture as prior
from phase4_return_aperture import (ROOT,HOME,DATA,run,read,sha,emit,check,dual,material,lock,METHODS)

ID = 'phase4_return_transfer_v1'
OUT = DATA/ID
PIN = '3800f215ad701ad65a1815aa459bc34620211339df56774ddbd19d390be5621f'
PINS = {'phase4_third_fixture_v3':'5c563f1d3a185e76bb6d6f1402455792c1f48e839f8936c98f845ce51abdeb7f',
        'phase4_third_crossover_v1':'0d43596af1c4249abc36f5171eaf872d2a88577f51448d103e0909d993e486c9'}
PARK,TEST = 'third_park','third_fixture'


def plan():
    p = prior.OUT
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==PIN==sha(HOME/prior.ID/'summary.json')
          and s['scores']==sha(p/'scores.json')==sha(HOME/prior.ID/'scores.json')
          and s['lock']==sha(p/'lock.json') and lock(p)==read(p/'lock.json')
          and prior.plan()==read(p/'start.json'),'unverified development histories')
    for g,h in PINS.items():
        root = DATA/g
        q = root/'fixture'
        report = read(q/'summary.json')
        check(sha(q/'summary.json')==h==sha(HOME/g/'fixture/summary.json') and report['fixture_passed']
              and report['physical']==sha(root/'lock.json')==sha(HOME/g/'lock.json')
              and report['scores']==sha(q/'scores.json')==sha(HOME/g/'fixture/scores.json')
              and report['lock']==sha(q/'lock.json') and read(q/'lock.json')==lock(q),
              'unverified outward control')
    limits = {}
    for k,t in s['tests'].items():
        seq = list(t['ranges'].values())
        check(all(x['n']==x['seen'] for x in seq),'missing historical measurement')
        limits[k] = max(x['high'] for x in seq if x['status']=='in_band')
    return dict(id=ID,parent=PIN,pins=PINS,groups={g:list(run.SLOTS) for g in PINS},
        upper=limits,inputs={**read(p/'start.json')['inputs'],Path(__file__).relative_to(ROOT).as_posix():sha(Path(__file__))},
        design='Archived stress test, no fitted threshold. Apply the fixed three aperture measures to '
        'all 8 third parks before and after 6 bilateral transactions. Retain the 2 holds, 2 left, '
        '2 right and 2 bilateral outward cases and every abstention. Compare both strict ordering '
        'and excursions above the earlier observed normal envelope. Evaluate fixed physical '
        'left/right and whole width tests after sealing optical estimates. Keep outward motion '
        'distinct from the previous stationary case. Report repeated starting states, not new trials.',
        authority=False,independent_trials=0,qualification=False)


def predict(cfg):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    cases = {}
    for g,names in cfg['groups'].items():
        group = cases[g] = {}
        for n in names:
            group[n] = {}
            for key in (PARK,TEST):
                with patch.object(prior,'POST',key):
                    group[n][key] = prior.observe(g,n)
            a,b = group[n].values()
            check(a['images'][:2]==b['images'][:2] and a['images'][2]!=b['images'][2],
                  'not a fresh paired view')
    check(plan()==cfg,'changed observations')
    emit(OUT/'predictions.json',cases)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,case):
    p = DATA/g/n
    files = read(HOME/g/'lock.json')
    d = read(dual.evidence(p,files,'run.json'))
    old = read(HOME/g/'fixture/scores.json')[n]
    with np.load(dual.evidence(p,files,'support.npz'),allow_pickle=False) as buf:
        nodes = buf['nodes']
    check(list(case)==[PARK,TEST] and d[PARK]['steps']==463 and d[TEST]['steps']==len(nodes)==475
          and d['closures']==3 and old['complete'] and d['fixture']['order']==old['order'],
          'wrong paired exposure')
    result = {}
    for k,t in ((PARK,463),(TEST,475)):
        x = case[k]
        check(x['images'][-1]==d[k]['digest'] and not x['authority']
              and all(prior.width(v)==x['values'][m] for m,v in x['views'][k].items())
              and x['values']['change']==x['delta']['opening_mm'],'changed optical input')
        spans = material.spans(nodes[143],nodes[t-1])
        original = old['physical']['initial' if k==PARK else 'final']
        check(all(abs(v['mm']-original[a]['mm'])<1.e-9 and v['action']==original[a]['action']
                  for a,v in spans.items()),'different span reconstruction')
        result[k] = dict(images=x['images'],values=x['values'],negative_depth=x['negative_depth'],
                         uncut=x['uncut'],actual=spans,authority=False,
                         origin=sha256(nodes[[143,352,t-1]].tobytes()).hexdigest())
    return dict(order=old['order'],views=result)


def summarize(rows,cfg):
    check({g:list(v) for g,v in rows.items()}==cfg['groups'],'different series')
    cases = [c for group in rows.values() for c in group.values()]
    for c in cases:
        a,b = c['views'].values()
        check(a['images'][:2]==b['images'][:2] and a['images'][2]!=b['images'][2]
              and not (a['authority'] or b['authority']),'wrong paired control')
    for n in run.SLOTS:
        a,b = [group[n] for group in rows.values()]
        check(a['order']!=b['order'] and a['views'][PARK]==b['views'][PARK],'different start')
    all_views = [q for c in cases for q in c['views'].values()]
    endpoints = [c['views'][TEST] for c in cases]
    tests = {}
    for m,limit in cfg['upper'].items():
        def above(x):
            v = x['values'][m]
            return v is not None and v>limit
        by_order = {k:sum(above(c['views'][TEST]) for c in cases if c['order']==k)
                    for k in ('hold','left_out','right_out','both_out')}
        alarms = [q for q in endpoints if q['actual']['right']['action']=='overstretch_veto']
        normals = [q for q in endpoints if q['actual']['right']['action']=='in_band']
        pairs = [(a['values'][m],b['values'][m]) for a in alarms for b in normals]
        tests[m] = dict(n=len(endpoints),seen=sum(q['values'][m] is not None for q in endpoints),
                        above=by_order,alarms=len(alarms),detected=sum(map(above,alarms)),
                        normals=len(normals),false=sum(map(above,normals)),pairs=len(pairs),
                        ordered=sum(a is not None and b is not None and a>b for a,b in pairs),
                        initial_above=sum(above(c['views'][PARK]) for c in cases))
    return dict(attempts=len(cases),starts=len({c['views'][PARK]['origin'] for c in cases}),
                endpoints=len({x['origin'] for x in endpoints}),tests=tests,
                uncut=sum(x['uncut'] for x in all_views),blank=sum(x['negative_depth'] for x in all_views),
                authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unsealed or repeated')
    rows = {g:{n:grade(g,n,x) for n,x in group.items()} for g,group in read(OUT/'predictions.json').items()}
    s = summarize(rows,cfg)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed source')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(s,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected seal')
        score(cfg,sys.argv[2])
