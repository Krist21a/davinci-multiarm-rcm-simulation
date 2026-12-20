"""Measure per-row and differential sensitivity to directional and opposing synthetic drift."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_chord_history_audit as prior
import phase4_chord_contrast as guard
from phase4_chord_history_audit import ROOT,HOME,DATA,sha,read,emit,check,lock,SLOTS,STAGE,run,PROFILES,SCALES

ID = 'phase4_chord_contrast_v1'
OUT = DATA/ID
PIN = '5b1f4a7f00fbfa0c6659a96653e7c6611165c859680acace08af6c244f07d764'
RULES = ('original','contrast','guarded','accepted')


def plan():
    p = prior.OUT
    check(sha(p/'summary.json')==PIN==sha(HOME/prior.ID/'summary.json') and
          sha(p/'scores.json')==read(p/'summary.json')['scores']==sha(HOME/prior.ID/'scores.json') and
          read(p/'lock.json')==lock(p) and sha(p/'lock.json')==read(p/'summary.json')['lock'] and
          read(p/'start.json')==prior.plan(),'changed screen')
    files = [Path(__file__),*(Path(m.__file__) for m in (guard,guard.history,prior))]
    return dict(id=ID,parent=PIN,slots=list(SLOTS),inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Use the greater within-pair change at return and approach as a repeat allowance. Test '
        'the full time range plus this allowance on each chord and each difference between two rows. '
        'Always include loading. Compare full method to raw range, added differences or repeat alone. '
        'Use the prior 384 scalar and common shifts, plus equal and opposite shifts of each pair '
        'through the same ramp and step profiles. Count exceedances of applied magnitude and measured '
        'range separately. Require both targets and no faults at or above 0.20 mm admitted. Report '
        'all remaining cases. No image, physical or qualification claim.',
        authority=False,qualification=False,independent_trials=0)


def variants(series):
    count = len(series['now'])
    for profile in PROFILES:
        for a,b in [*( (i,None) for i in range(-1,count)),*zip(*np.triu_indices(count,1))]:
            for step in SCALES:
                for sign in (-1,1):
                    delta = sign*step
                    shifted = prior.perturb(series,profile,a,delta)
                    if b is not None:
                        shifted = prior.perturb(shifted,profile,b,-delta)
                    yield dict(profile=profile,pattern='opposite' if b is not None else 'single' if a>=0 else 'all',
                               a=int(a),b=None if b is None else int(b),um=delta),shifted


def measure(series):
    trials = []
    for spec,changed in variants(series):
        r = guard.evaluate(changed)
        trials.append(dict(spec,**{k:r[k] for k in RULES}))
    return dict(series=series,base=guard.evaluate(series),tests=trials)


def predict(cfg):
    p = read(prior.OUT/'predictions.json')['current'][run.ID]
    rows = {n:measure(x[STAGE]['series']) if x else {} for n,x in p.items()}
    check(plan()==cfg,'changed optical inputs')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    check(list(rows)==list(SLOTS),'missing attempts')
    accepted = 0
    tests = []
    for n,x in rows.items():
        if n in SLOTS[:2]:
            check(not x,'unavailable observation')
            continue
        check(measure(x['series'])==x,'invalid sensitivity comparison')
        accepted += x['base']['accepted']
        tests.extend(x['tests'])
    table = {}
    for k in ('single','all','opposite'):
        sub = [x for x in tests if x['pattern']==k]
        counts = {}
        for v,threshold in [('all',0),('above_120',121),('at_least_200',200)]:
            a = [x for x in sub if abs(x['um'])>=threshold]
            counts[v] = dict(n=len(a),**{r:sum(x[r] for x in a) for r in RULES})
        table[k] = counts
    approved = accepted==2 and not any(x['at_least_200']['accepted'] for x in table.values())
    return dict(targets=accepted,tests=table,screen=approved,authority=False,qualification=False,
                independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unsealed prediction')
    rows = read(OUT/'predictions.json')
    summary = summarize(rows)
    check(plan()==cfg and lock(OUT)==read(OUT/'lock.json'),'changed inputs')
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
