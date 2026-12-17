"""Does a second independent optical heading veto the previously observed misalignment?"""
from pathlib import Path
import sys

import numpy as np

import phase4_second_plane as plane
from phase4_second_plane import HOME,ROOT,DATA,read,sha,check,emit,exp,live,SLOTS,review,native,prior,lock
import phase4_second_interlock as guard

ID = 'phase4_second_heading_v1'
OUT = DATA/ID
BASE = HOME/plane.ID
PIN = 'cfdb94fb6da42ca175e1b6215186769f1999f930514c8ea74f64c7ad2eeb691e'


def registration():
    check(sha(BASE/'summary.json')==PIN and read(BASE/'start.json')==plane.registration()
          and read(BASE/'lock.json')==lock(plane.OUT)
          and read(BASE/'summary.json')==dict(plane.summarize(read(BASE/'scores.json')),
              scores=sha(BASE/'scores.json'),lock=sha(BASE/'lock.json')),'changed comparison')
    files = [Path(__file__),Path(guard.__file__),Path(plane.__file__),Path(prior.__file__),
             Path(guard.reference.__file__),review.reach.DESIGN]
    files += [BASE/(k+'.json') for k in ('summary','lock','scores','start')]
    return dict(id=ID,parent=PIN,files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Known cases. Use the two measured near positions directly, no tool recentering or plane '
               'projection. Keep the optical centre, full-span shift, 4.75 degrees and second stroke cap '
               'of 2 mm. Require start geometry and both end orientations in the current view and separately '
               'against the eighth uncut optical axes. The latter can veto both frames but cannot change '
               'the plan. Compare every candidate, including vetoes, on the same locked physical records. '
               'Count any accepted pair failing precision, mechanical or topology tests. Preserve all '
               'missing images and timing records. No authorization, offline selection, or new families.')


def predict():
    start = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',start)
    station = read(HOME/exp.ID/'registration.json')['station']
    pred = read(exp.OUT/'continuation/predictions.json')
    models = review.reach.constants()
    result = {}
    for name in SLOTS:
        log = read(exp.OUT/name/'run.json')
        result[name] = None
        if not log['continuation'].get('confirmed'):
            check(not any(k in log for k in live.EXTENSION),'missing measurements')
            continue
        keys = live.EXTENSION
        frames = [pred[name]['landmarks'][k] for k in keys]
        rows = [log[k] for k in keys]
        try:
            item = guard.proposal(log['observations']['settled'],log['continuation']['plan'],
                                  frames,rows,station,*models)
        except ValueError as exc:
            item = dict(projections=[],accepted=False,reason=str(exc))
        if item['accepted']:
            check(guard.closed_adjustment(item).tolist()==item['projections'][-1]['start_q'],
                  'changed closed pose')
        result[name] = item
    check(start==registration(),'inputs changed')
    emit(OUT/'predictions.json',result)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    check(list(rows)==SLOTS and [n for n,x in rows.items() if x]==SLOTS[:2],'wrong comparison slots')
    controls = read(HOME/prior.ID/'scores.json')
    records = [v for v in rows.values() if v]
    bad = good = 0
    for name,case in rows.items():
        if not case:
            continue
        trials = case['trials']
        check(len(trials) in (0,2) and case['precise']==controls[name]['precise']
              and case['accepted']==bool(trials and all(x['current'] and x['reference'] for x in trials)),
              'changed veto')
        controls[name]['projected'] = [x['score'] for x in trials]
        valid = case['precise'] and len(trials)==2 and all(x['score']['passed'] for x in trials)
        good += int(case['accepted'] and valid)
        bad += int(case['accepted'] and not valid)
    return dict(slots=len(rows),present=len(records),current_only=sum(bool(v['trials']) and
                all(x['current'] for x in v['trials']) for v in records),
                accepted=sum(v['accepted'] for v in records),verified=good,false_acceptance=bad,
                all_projections=prior.summarize(controls),passed=good==4 and not bad,
                authority=False,qualification=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==registration(),'changed predictions')
    proposals = read(OUT/'predictions.json')
    controls = read(HOME/prior.ID/'scores.json')
    model,_,_ = review.reach.constants()
    runtime = native.initial.LuaRuntime()
    rows = {}
    for name,item in proposals.items():
        rows[name] = None
        if not item:
            continue
        folder = exp.OUT/name
        case = rows[name] = dict(accepted=item['accepted'],reason=item.get('reason'),trials=[],
                                 precise=controls[name]['precise'])
        with np.load(folder/'support.npz',allow_pickle=False) as z:
            axes = guard.geo.orthogonal([z['u'],z['v'],np.cross(z['u'],z['v'])])
            nodes = z['nodes']
        baseline = native.base.DamageBaseline(read(folder/'uncut.json'))
        edges = read(folder/'final.json')
        for i,target in enumerate(item['projections']):
            score = prior.assess(runtime,model,axes,nodes[263+i],edges,baseline,target)
            case['trials'].append(dict(current=target['current']['ok'],reference=target['reference']['ok'],
                                      maximum_deg=max(a[k] for a in target['reference']['angles']
                                                      for k in ('hinge_deg','blade_deg','shaft_deg')),
                                      score=score))
    result = summarize(rows)
    check(read(OUT/'start.json')==registration(),'changed comparison')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,scores=sha(OUT/'scores.json'),lock=pin))
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction digest')
        score(sys.argv[2])
