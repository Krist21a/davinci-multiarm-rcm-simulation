"""Replay immutable chord histories. Fault injections change measurements, never images or material."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_chord_history as guard
import phase4_approach_baselines as parent
from phase4_approach_baselines import (ROOT,HOME,DATA,sha,read,emit,check,lock,prior,run,ORDINARY,
                                      SLOTS,STAGE,AFTER,CONFIRM,NEAR)

ID = 'phase4_chord_history_v1'
OUT = DATA/ID
SOURCE = '39944e657d38975c8d4b5df7bad1fec7a6e32d14feda3945102987a270d31459'
MODEL = 'bea9ffef7e278bd8666e7f9b62e89d3cc31cf2860875f443e96267465c5c214a'
SCALES = tuple(range(25,301,25))
PROFILES = ('jump','ramp')
RULES = ('recent','medians','accepted')


def plan():
    for module,pin in ((parent,SOURCE),(prior,MODEL)):
        p = module.OUT
        check(sha(p/'summary.json')==pin==sha(HOME/module.ID/'summary.json') and
              sha(p/'scores.json')==read(p/'summary.json')['scores']==sha(HOME/module.ID/'scores.json') and
              read(p/'lock.json')==lock(p) and sha(p/'lock.json')==read(p/'summary.json')['lock']
              and read(p/'start.json')==module.plan(),'changed baseline')
    files = [Path(__file__),*(Path(m.__file__) for m in (guard,parent,prior,prior.stress,parent.eye))]
    return dict(id=ID,parent=SOURCE,controls=MODEL,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        raw=parent.schedule(),park=prior.stress.schedule(),profiles=list(PROFILES),microns=list(SCALES),
        design='One current optical reading per row. Compare to all six original reference widths. '
        'Add a 0.12 mm per-row range from loading, both post-cut anchors, both near views and now. '
        'The arrival before stroke three remains in all median tests, not in the post-cut row range. '
        'Include all 77 paired stress exposures, 8 ordinary controls, 8 after-cut negatives, two target '
        'positions and two prior stops. In a separate measurement-only stress test freeze shaft and '
        'image evidence, then inject signed changes of 25 to 300 micrometres on each single row '
        'and all rows together. Test a jump at the final reading and accumulation by thirds across '
        'returns, approach and final view. Keep any disagreement with injected magnitude. Require '
        'both target observations, no joint archived adverse or displaced acceptance, no crossing '
        'a cut and no acceptance at 200 micrometres or more. No physical slip claim.',
        authority=False,independent_trials=0,qualification=False)


def perturb(series,profile,index,delta):
    check(profile in PROFILES and list(series)==[*guard.BASES,'now'],'wrong anchors')
    n = len(series['now'])
    check(-1<=index<n and abs(delta) in SCALES,'different fault')
    shift = np.zeros(n)
    shift[:] = delta*.001
    if index!=-1:
        shift[np.arange(n)!=index] = 0.
    levels = [0.,0.,1./3.,1./3.,2./3.,2./3.,1.] if profile=='ramp' else [0.]*6+[1.]
    return {k:(np.asarray(x)+a*shift).tolist() for (k,x),a in zip(series.items(),levels,strict=True)}


def faults(series):
    rows = []
    for profile in PROFILES:
        for i in range(-1,len(series['now'])):
            for z in SCALES:
                for sign in (-1,1):
                    changed = perturb(series,profile,i,sign*z)
                    test = guard.screen(changed)
                    rows.append(dict(profile=profile,index=i,um=sign*z,
                       loaded_mm=float(np.max(abs(np.subtract(changed['now'],changed['arrival'])))),
                       **{k:test[k] for k in RULES}))
    return rows


def observe():
    past = read(prior.OUT/'predictions.json')
    park = {}
    for g,batch in prior.stress.schedule().items():
        park[g] = {}
        for n,ticks in batch.items():
            seq = past[g][n]
            check([v['tick'] for v in seq]==ticks,'missing challenge')
            park[g][n] = [dict(test=guard.evaluate(v['test']),gate=v['gate'],tick=v['tick'],
                               images=v['test']['images']) for v in seq]
    data = read(parent.OUT/'predictions.json')
    current = {}
    for g,cohort in parent.schedule().items():
        current[g] = {}
        for n,slots in cohort.items():
            items = current[g][n] = {}
            for k,t in slots.items():
                r = data[g][n][k]
                check(t==r['tick'] and not r['authority'],'changed approach')
                surface = r['levels']['approach']['stable']
                values = dict(tick=t,surface=surface,test=None,gate=None,series=None,injections=[])
                if k not in AFTER:
                    # The previous still reread reused the near bearings. Count ONE current estimate.
                    x = r['candidates'][CONFIRM]
                    values.update(test=guard.evaluate(x),images=x['images'])
                    if g==run.ID:
                        earlier = r['candidates'][NEAR]
                        check(k==STAGE and x['accepted'] and earlier['accepted'] and x['rows']==earlier['rows'] and
                              all(np.allclose(a['hit']['pixel'],b['hit']['pixel'],rtol=0.,atol=1.e-9)
                                  for a,b in zip(x['stations'],earlier['stations'],strict=True)),'not shared rays')
                        series = guard.history(x['widths'],x['rows'])
                        values.update(series=series,gate=bool(surface and r['wide']['accepted']),injections=faults(series))
                items[k] = values
    return dict(park=park,current=current)


def predict(cfg):
    rows = observe()
    check(plan()==cfg,'changed inputs')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(rows):
    past = read(prior.OUT/'scores.json')
    latest = read(parent.OUT/'scores.json')
    for g,batch in rows['park'].items():
        for n,seq in batch.items():
            for r,x in zip(seq,past[g][n],strict=True):
                check(r['images']==x['test']['images'] and r['tick']==x['tick'],'unmatched fixture')
                r.update(history=x['history'],excursion=x['excursion'],adverse=any(
                    v['action']!='in_band' for a in ('loaded','relative') for v in x[a].values()))
    for g,batch in rows['current'].items():
        for n,seq in batch.items():
            for k,r in seq.items():
                x = latest[g][n][k]
                check(r['tick']==x['tick'],'unmatched stage')
                r.update(history=x['history'],excursion=not x['fixed'],
                         adverse=not all(parent.audit.in_band(v) for v in x['material'].values()))
    return rows


def summarize(rows):
    groups = {k:[] for k in ('park','ordinary','after_cut','candidate')}
    check(list(rows['park'])==list(prior.stress.PINS) and list(rows['current'])==list(parent.schedule()),
          'missing records')
    injected = []
    for g,batch in rows['park'].items():
        check(list(batch)==list(SLOTS),'missing calibration slot')
        for n,seq in batch.items():
            check([r['tick'] for r in seq]==prior.stress.schedule()[g][n],'missing stress exposure')
            groups['park'].extend(seq)
    for g,batch in rows['current'].items():
        check(list(batch)==list(SLOTS),'missing slot')
        for n,seq in batch.items():
            check(list(seq)==list(parent.schedule()[g][n]),'unscheduled image')
            for k,x in seq.items():
                group = 'candidate' if g==run.ID else 'after_cut' if k in AFTER else 'ordinary'
                if group=='candidate':
                    check(x['injections']==faults(x['series']) and x['test']==guard.screen(x['series']),
                          'changed injected readings')
                    injected.extend(x['injections'])
                else:
                    check(not x['injections'] and x['gate'] is None,'wrong controls')
                groups[group].append(x)
    stats = {}
    for k,seq in groups.items():
        chosen = [q for q in seq if q['test'] and q['test']['accepted']]
        joint = [q for q in chosen if q['gate']]
        stats[k] = dict(n=len(seq),histories=len({q['history'] for q in seq}),
            adverse=sum(q['adverse'] for q in seq),surface=sum(q.get('surface',False) for q in seq),
            local=len(chosen),joint=len(joint),errors=sum(q['adverse'] or q['excursion'] for q in joint))
    injection = {}
    for mode in PROFILES:
        for pattern in ('single','all'):
            sub = [x for x in injected if x['profile']==mode and (x['index']==-1)==(pattern=='all')]
            result = injection[mode+'_'+pattern] = {}
            for key,seq in [('all',sub),('above_120',[x for x in sub if abs(x['um'])>120]),
                            ('at_least_200',[x for x in sub if abs(x['um'])>=200]),
                            ('outside_loaded',[x for x in sub if x['loaded_mm']>.12])]:
                result[key] = dict(n=len(seq),**{m:sum(x[m] for x in seq) for m in RULES})
    ok = bool(stats['candidate']['joint']==2 and not stats['after_cut']['surface'] and
              not any(v['errors'] for v in stats.values()) and all(
              not v['at_least_200']['accepted'] and not v['outside_loaded']['accepted']
              for v in injection.values()))
    return dict(groups=stats,faults=injection,screen=ok,qualification=False,authority=False,
                independent_trials=0)


def score(cfg,pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unsealed prediction')
    rows = grade(read(OUT/'predictions.json'))
    summary = summarize(rows)
    check(plan()==cfg and read(OUT/'lock.json')==lock(OUT),'changed records')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --score and prediction seal')
        score(cfg,sys.argv[2])
