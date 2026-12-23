"""Check concentric lens support on existing wide projections. No intermediate poses or commands."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_parked_silhouette_audit as parent
import phase4_work_window as work
from phase4_parked_silhouette_audit import HOME,DATA,ROOT,read,sha,check,emit,lock,optical

ID = 'phase4_parked_aperture_v1'
OUT = DATA/ID
PIN = 'a6aad7041b09c156795f2080c66058e52fedde5067a03a5637ab0fd707dbadaf'
EXTRA = optical.eye.policy.CLEARANCE_PX
LENSES = {'work':work.SHAPE,'full':work.FULL}


def plan(pin):
    p = HOME/parent.ID
    check(sha(p/'summary.json')==pin==PIN==sha(parent.OUT/'summary.json')
          and sha(p/'scores.json')==read(p/'summary.json')['scores']==sha(parent.OUT/'scores.json')
          and read(p/'start.json')==parent.plan(parent.PIN) and EXTRA==10.,'different visibility study')
    files = [Path(__file__),*(Path(m.__file__) for m in (parent,work,optical,optical.eye.policy))]
    return dict(id=ID,source=PIN,inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        authority=False,qualification=False,independent_trials=0,extra_px=EXTRA,
        design='Post hoc diagnostic, unchanged nine wide exposures, no new pixels generated. '
        'Use the half-pixel convention at the same optical axis and pitch. Compare native WORK '
        'and its full sensor reference. Test the measured bank box and tip first. Separately '
        'score the entire projected tip-pivot segment and measured bank with the full two-mm '
        'framing allowance. Also require the original ten wide pixels beyond the allowance '
        'for foreground separation. Count joint framing and separation, not camera or cut '
        'permission. Full-sensor visibility is geometric only. Never choose commands from it.')


def margin(points,shape):
    # Distances to extreme pixel centres, reported in wide-frame pixel units.
    scale = optical.FOCAL/work.FOCAL
    half = (np.asarray(shape[::-1])-1.)*.5*scale
    offsets = np.abs(np.asarray(points)-optical.CENTER)
    check(offsets.ndim==2 and offsets.shape[1]==2 and np.isfinite(offsets).all(),'invalid projections')
    return float((half-offsets).min())


def forecast():
    prior = read(HOME/parent.ID/'scores.json')['rows']
    return {n:[dict(digest=r['digest'],pad=r['allowance_px'],
        edge={k:margin([r['tip'],*r['bank']],shape) for k,shape in LENSES.items()})
        for r in sequence] for n,sequence in prior.items()}


def predict(pin):
    cfg = plan(pin)
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',dict(forecast=forecast()))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def evaluate(obs,r,c,shot):
    check(obs['digest']==r['digest'] and r['tip']==shot['tip_px'] and c['covered'],
          'unbound visual geometry')
    segment = shot['projection']['projected_px']
    edge = {k:margin([*segment,*r['bank']],shape) for k,shape in LENSES.items()}
    separation = min(c['clearance_px']+[optical.rectangle(b,r['bank']) for b in r['objects']],default=None)
    return dict(edge=edge,separation=separation,tick=shot['tick'])


def summarize(pred,rows):
    check(pred==forecast() and list(rows)==list(pred),'missing lens comparison')
    totals = {}
    for k in LENSES:
        tip = segment = both = triggered = 0
        for n,seq in rows.items():
            for r,p in zip(seq,pred[n],strict=True):
                check(r['edge'][k]<=p['edge'][k]+1.e-10 and r['edge']['work']<=r['edge']['full']
                      and set(r['edge'])==set(LENSES),'inconsistent projected extent')
                tip += int(p['edge'][k]>=p['pad'])
                good = r['edge'][k]>=p['pad']
                segment += int(good)
                separated = r['separation'] is None or r['separation']>p['pad']+EXTRA
                both += int(good and separated)
                triggered += int(good and separated and r['separation'] is not None)
        totals[k] = dict(tip_and_bank=tip,segment_and_bank=segment,both=both,with_foreground=triggered)
    return dict(counts=totals,exposures=sum(map(len,rows.values())),slots=len(rows),
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    pred = forecast()
    def verify():
        check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json')
              and read(OUT/'start.json')==plan(PIN) and not (OUT/'scores.json').exists()
              and read(OUT/'predictions.json')==dict(forecast=pred),'unverified forecast')
    verify()
    previous = read(HOME/parent.ID/'scores.json')
    p = HOME/parent.BASE/'field'
    check(sha(p/'scores.json')==read(p/'summary.json')['scores'],'different projections')
    truth = read(p/'scores.json')
    rows = {n:[evaluate(*v) for v in zip(seq,previous['rows'][n],previous['checks'][n],
                   truth[n]['field']['shots'],strict=True)] for n,seq in pred.items()}
    summary = summarize(pred,rows)
    verify()
    emit(OUT/'scores.json',dict(forecast=pred,rows=rows))
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'expected registered seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
