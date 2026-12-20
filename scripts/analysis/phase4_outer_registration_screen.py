"""Compare independent local contour, depth and joint motion estimates at open arrival."""
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_matched_outer_screen as paired
import phase4_outer_registration as optics
from phase4_matched_outer_screen import (prior,ROOT,DATA,HOME,check,read,sha,emit,lock,clock,candidate,reader,matched)

ID = 'phase4_outer_registration_v1'
OUT = DATA/ID
PIN = 'a64f24226704cc4284dc99f002da26c4e10a94b3d8748307efebfb85c57dcf4e'
MODES = optics.fit.MODES


def plan():
    p = paired.OUT
    s = read(p/'summary.json')
    check(PIN==sha(p/'summary.json')==sha(HOME/paired.ID/'summary.json') and
          s['scores']==sha(p/'scores.json') and s['lock']==sha(p/'lock.json') and
          read(p/'lock.json')==lock(p) and read(p/'start.json')==paired.plan(),'changed crossed study')
    files = [Path(__file__),*(Path(m.__file__) for m in (paired,optics,optics.fit,matched,reader,reader.eye))]
    return dict(id=ID,previous=PIN,criteria=prior.plan(),modes=list(MODES),authority=False,qualification=False,
        independent_trials=0,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Same two approach images and four native axial observations. Against them evaluate '
        'the existing contour, depth and joint estimators separately by row. Keep both original '
        'patch scales, front and wall masks, metal exclusion, original 0.12 mm cycle, one-pixel '
        'round trip, one-pixel diameter and fresh surface depth. Use unchanged earlier fusion, '
        'direct measurement and all five-reference limits. Keep every shutter including repeats. '
        'Report all three arms. Only six physically corroborated exposures permit a later '
        'independent negative screen. No motion, post-selection, new thresholds or qualification.')


def predict():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    old = read(clock.prior.OUT/'predictions.json')[candidate.ID]
    hd = prior.exp.hd
    rows = {}
    with (prior.run.optics(),prior.run.route.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask,
          patch.object(reader,'examine',matched.register)):
        check(hd.hold.WORKER==prior.flow.CALIBRATED,'different reader')
        for mode in MODES:
            print('observing',mode,flush=True)
            with patch.object(reader,'transfer',partial(optics.transfer,mode=mode)):
                rows[mode] = {n:prior.observe(n,ask,old[n]) for n in prior.SLOTS}
    check(plan()==cfg,'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def summarize(rows):
    check(list(rows)==list(MODES),'missing method')
    groups = {}
    first = None
    for mode,group in rows.items():
        metrics = prior.summarize(group)
        shots = [x for seq in group.values() for x in seq]
        pairs = [(x['images'],x['geometry']) for x in shots]
        check(first is None or pairs==first,'unpaired material or cameras')
        first = pairs
        stations = [s for x in shots for s in x['estimate']['stations']]
        for s in stations:
            check(len(s['tests'])==4 and all(t is None or t['mode']==mode and t['radius']==r
                  and t['cycle_mm']<=.12 and t['cycle_px']<=1. for r,t in
                  zip(optics.fit.RADII*2,s['tests'],strict=True)),'unverified round trip')
        groups[mode] = dict(metrics,rows=len(stations),complete=sum(all(s['tests']) for s in stations),
                            consistent=sum('point' in s for s in stations))
    return dict(groups=groups,authority=False,qualification=False,independent_trials=0)


def score(pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==plan()
          and not (OUT/'scores.json').exists(),'different experiment or existing grade')
    rows = {k:{n:prior.grade(n,seq) for n,seq in values.items()}
            for k,values in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    check(read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==plan(),'changed predictions')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    for k,v in report['groups'].items():
        print(k,{f:v[f] for f in ('rows','complete','consistent','available','usable','primary','joint')},flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(sys.argv[1:2]==['--score'] and len(sys.argv)==3,'expected --score and locked predictions')
        score(sys.argv[2])
