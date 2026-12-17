"""Does a separate pre-cut direction check refuse the misaligned stored 2 mm adjustment?"""
from pathlib import Path
import sys

import numpy as np

import phase4_second_heading as baseline
from phase4_second_heading import HOME,ROOT,DATA,read,sha,check,emit,exp,live,SLOTS,review,native,prior,lock
import phase4_second_adjustment as control

ID = 'phase4_second_guarded_v1'
OUT = DATA/ID
BASE = HOME/baseline.ID
PIN = '700b3f1a5d78cea5f27ffd08d3eacda312eb3573b2083e1310a6653177ae30bf'


def registration():
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==baseline.registration()
          and read(BASE/'lock.json')==lock(baseline.OUT)
          and read(BASE/'summary.json')==dict(baseline.summarize(read(BASE/'scores.json')),
              scores=sha(BASE/'scores.json'),lock=sha(BASE/'lock.json')),'changed veto comparison')
    files = [Path(__file__),Path(control.__file__),Path(baseline.__file__),Path(prior.__file__),
             Path(control.restage.__file__),Path(control.heading.__file__),review.reach.DESIGN]
    files += [BASE/(k+'.json') for k in ('summary','lock','scores','start')]
    return dict(id=ID,parent=PIN,files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Exploratory recombination of known development cases after examining failures. '
               'Reproduce the locked 2 mm full-span displacements exactly before scoring. Retain the '
               'original absolute optical positions for precision and the registered tip-relative '
               'kinematics, no refit or switching. Apply the initial orientation veto independently '
               'on both frames, also checking the current absolute optical front. Keep prior stops. '
               'The only output eligible for future testing is a closed position, never an opening, '
               'advance, cut, release or withdrawal. Require all four paired histories and no false '
               'acceptance for a full pass. No independent verification claim or qualification.')


def predict():
    start = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    station = read(HOME/exp.ID/'registration.json')['station']
    frames = read(exp.OUT/'continuation/predictions.json')
    earlier = read(prior.OUT/'predictions.json')
    settings = read(HOME/prior.ID/'start.json')['settings']
    models = review.reach.constants()
    result = {}
    for name in SLOTS:
        log = read(exp.OUT/name/'run.json')
        result[name] = None
        if not log['continuation'].get('confirmed'):
            check(not earlier[name] and not any(k in log for k in live.EXTENSION),'missing near views')
            continue
        views = [frames[name]['landmarks'][k] for k in live.EXTENSION]
        rows = [log[k] for k in live.EXTENSION]
        item = control.proposal(log['observations']['settled'],log['continuation']['plan'],
                                views,rows,station,*models,settings)
        check({k:item[k] for k in earlier[name]}==earlier[name],'different displacement')
        if item['accepted']:
            check(control.command(item).tolist()==earlier[name]['projections'][-1]['start_q'],'wrong pose')
        result[name] = item
    check(start==registration(),'changed optical basis')
    emit(OUT/'predictions.json',result)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    reference = read(HOME/prior.ID/'scores.json')
    for name,case in rows.items():
        if case is None:
            check(not reference[name]['approached'],'unexplained missing pair')
            continue
        check([t['score'] for t in case['trials']]==reference[name]['projected']
              and len(case['trials'])==2 and all((t['maximum_deg']<=5. or not t['reference'])
                                                  for t in case['trials']),'changed original scores')
    return baseline.summarize(rows)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration(),'changed prediction')
    records = read(OUT/'predictions.json')
    original = read(HOME/prior.ID/'scores.json')
    model,_,_ = review.reach.constants()
    runtime = native.initial.LuaRuntime()
    result = {}
    for name,item in records.items():
        result[name] = None
        if not item:
            continue
        folder = exp.OUT/name
        row = result[name] = dict(accepted=item['accepted'],precise=original[name]['precise'],trials=[])
        with np.load(folder/'support.npz',allow_pickle=False) as z:
            axes = control.geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
            nodes = z['nodes']
        baseline_edges = native.base.DamageBaseline(read(folder/'uncut.json'))
        edges = read(folder/'final.json')
        for i,(target,test) in enumerate(zip(item['projections'],item['checks'],strict=True)):
            score = prior.assess(runtime,model,axes,nodes[263+i],edges,baseline_edges,target)
            angles = test['reference']['angles']
            row['trials'].append(dict(current=test['current']['ok'],reference=test['reference']['ok'],
                                      maximum_deg=max(a[k] for a in angles for k in ('hinge_deg','blade_deg','shaft_deg')),
                                      score=score))
    report = summarize(result)
    check(read(OUT/'start.json')==registration(),'changed input')
    emit(OUT/'scores.json',result)
    emit(OUT/'summary.json',dict(report,scores=sha(OUT/'scores.json'),lock=pin))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction digest')
        score(sys.argv[2])
