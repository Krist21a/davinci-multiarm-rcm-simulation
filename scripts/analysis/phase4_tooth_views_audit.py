"""Paired assessment of new recovered images with the existing two-cut independent verifier."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_tooth_views_v1 as trial
from run_phase4_tooth_views_v1 import (ROOT,HOME,DATA,SLOTS,read,sha,emit,check,prior,study,REPORT,task)
import phase4_reacquire_audit as optics
import phase4_reacquire_physics as physics

ORIGINAL_PLAN = optics.plan
CONTROL = 'fe01c62a3eab5129d188a2645c1d25a71d9477d8d2aa61a9aae39141b677c005'


def plan(pin):
    # Bind only the new archive location and protocol to the existing fixed-camera reader.
    with patch.object(optics,'trial',trial):
        cfg = ORIGINAL_PLAN(pin)
    cfg['inputs'].update({p.relative_to(ROOT).as_posix():sha(p) for p in
                          (Path(__file__),Path(physics.__file__),Path(trial.__file__))})
    cfg.update(control=CONTROL,response=read(trial.SPEC)['response'])
    return cfg


def predict(pin):
    cfg = plan(pin)
    with (patch.multiple(optics,trial=trial,OUT=REPORT),patch.object(optics,'plan',plan)):
        # optics.predict verifies the design a second time before sealing.
        optics.predict(cfg)


def paired(rows,old,plans):
    def summary(r):
        views = r['observation']['observed']
        frames = [s for pair in views for s in pair['shots']]
        values = [r['spans'][str(t)] for t in task.TICKS]
        ok = [all(m['action']=='in_band' for m in x.values()) for x in values]
        missing = [not s['hold']['hd']['usable'] or not s['hold']['transverse']['usable'] for s in frames]
        return dict(normal=sum(ok),missing=sum(missing),
                    false_normal=sum(s['hold']['normal'] and not y for s,y in zip(frames,ok,strict=True)),
                    false_veto=sum(not s['hold']['normal'] and y for s,y in zip(frames,ok,strict=True)),
                    physical=all(ok),local=all(p['normal'] for p in views),
                    late=pending(views[-1]),all_views=all(pending(v) for v in views))
    def pending(v):
        return bool(v['normal'] and v['geometry']['approach'] is not None)
    out = {}
    for n,r in rows.items():
        base = old[n]
        check(base['verified'] and plans[n]['wide']['mm'][1]==plans[n]['native']['mm'][1],'wrong baseline')
        if not r['verified']:
            out[n] = dict(original=summary(base),current=None)
            continue
        a,b = (x['observation']['paired'] for x in (base,r))
        check(a[:7]==b[:7] and len(b)==len(a)==11,'mismatched first two cuts')
        out[n] = dict(original=summary(base),current=summary(r))
    return out


def score(pin):
    def verify():
        cfg = read(REPORT/'start.json')
        check(cfg==plan(cfg['physical']) and pin==sha(REPORT/'lock.json')
              and study.lock(REPORT)==read(REPORT/'lock.json') and not (REPORT/'scores.json').exists(),
              'unsealed or already scored')
        p = HOME/prior.ID/'audit'
        check(sha(p/'summary.json')==cfg['control']==CONTROL and
              sha(p/'scores.json')==read(p/'summary.json')['scores'],'unverified comparison')
        return cfg
    cfg = verify()
    raw = read(REPORT/'predictions.json')
    batch,files = read(trial.OUT/'registration.json'),read(trial.OUT/'lock.json')
    with patch.object(physics,'trial',trial):
        rows = {n:physics.compare(n,raw[n],files,batch) for n in SLOTS}
    result = physics.summarize(rows,cfg)
    comparison = paired(rows,read(HOME/prior.ID/'audit/scores.json'),study.proposals())
    check(cfg==verify(),'changed inputs')
    emit(REPORT/'scores.json',rows)
    emit(REPORT/'summary.json',dict(result,comparison=comparison,lock=pin,
         scores=sha(REPORT/'scores.json'),scorer=sha(Path(__file__))))
    print(result,flush=True)
    print('seal',sha(REPORT/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply physical or image seal')
    (predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
