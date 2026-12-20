"""Test the same optical comparisons with constrained, dense, common-surface normal flow."""
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_outer_normal as optics
import phase4_outer_registration_screen as parent
from phase4_outer_registration_screen import prior,ROOT,DATA,HOME,check,read,sha,emit,lock,clock,candidate,reader

ID = 'phase4_outer_normal_v1'
OUT = DATA/ID
PIN = '231255ad68568ef0e79b589004ba7ffeb62431d9512aec396d8df303f09093b2'
MODES = optics.MODES
PARENT = parent.OUT
PLAN = parent.plan
OLD_MODES = parent.MODES


def plan():
    with patch.object(parent,'MODES',OLD_MODES):
        original = PLAN()
    p = PARENT
    s = read(p/'summary.json')
    check(PIN==sha(p/'summary.json')==sha(HOME/'phase4_outer_registration_v1'/'summary.json') and
          s['scores']==sha(p/'scores.json') and s['lock']==sha(p/'lock.json') and
          read(p/'lock.json')==lock(p) and read(p/'start.json')==original,'different patch study')
    files = [Path(__file__),*(Path(m.__file__) for m in (parent,optics,optics.fit,reader))]
    return dict(id=ID,previous=PIN,modes=list(MODES),criteria=prior.plan(),
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        design='Two approaches, both existing patch scales, all common native depth pixels. Fit the '
        'material normal equation on the observed transverse axis alone, and with axial depth as '
        'a nuisance parameter. Compare every original shutter. No matching across changing masks, '
        'moving the origin or approximating current depth from a prior. Keep both directions, cycles, '
        'one-pixel diameter, five original registration references, four individual proposals, '
        'their common centre, original motion, blade and physical checks. Report each arm separately. '
        'All six required before a negative study. No authority, thresholds or independent trials.',
        authority=False,independent_trials=0,qualification=False)


def summarize(rows):
    with patch.object(parent,'MODES',MODES):
        return parent.summarize(rows)


def predict():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    old = read(clock.prior.OUT/'predictions.json')[candidate.ID]
    hd = prior.exp.hd
    rows = {}
    with (prior.run.optics(),prior.run.route.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        check(hd.hold.WORKER==prior.flow.CALIBRATED,'different reader')
        for mode in MODES:
            print('observing',mode,flush=True)
            with patch.object(reader,'examine',partial(optics.register,mode=mode)):
                rows[mode] = {n:prior.observe(n,ask,old[n]) for n in prior.SLOTS}
    check(plan()==cfg,'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(sys.argv[1:2]==['--score'] and len(sys.argv)==3,'expected --score and locked predictions')
        with patch.multiple(parent,OUT=OUT,plan=plan,MODES=MODES):
            parent.score(sys.argv[2])
