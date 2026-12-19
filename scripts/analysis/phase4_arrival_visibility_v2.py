"""Regrade the sealed arrival screen with the recovery-aware primary shutter clock."""
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_arrival_visibility as prior
from phase4_arrival_visibility import (DATA,HOME,ROOT,read,sha,emit,check,run,still,screen,lock)
import phase4_resume_timeline as clock

ID = 'phase4_arrival_visibility_v2'
OUT = DATA/ID
PARENT = 'f315710725cbf5f45341474ea22c90f4b0ede075201ed4cb855eb4578a810647'
PREDICTION = '35a5fdeee68320843ebfbe3db5a47021f44b1bd39abc4d7e89118b8e4415be81'


def plan():
    p = prior.OUT
    s = read(p/'summary.json')
    check(sha(p/'summary.json')==PARENT==sha(HOME/prior.ID/'summary.json') and
          s['lock']==sha(p/'lock.json')==PREDICTION and read(p/'lock.json')==lock(p) and
          s['scores']==sha(p/'scores.json') and read(p/'start.json')==prior.plan(),
          'changed original analysis')
    files = [Path(__file__),*(Path(m.__file__) for m in (prior,clock,run,screen.trial.bridge,still.chain))]
    return dict(id=ID,parent=PARENT,lock=PREDICTION,authority=False,qualification=False,independent_trials=0,
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                amendment='Use the same recovery-aware step origin as the live trials when grading primary '
                'blade images. Keep every sealed prediction, old receipt, shutter stamp, pose tolerance, '
                'passive check and screening criterion. Require the replayed primary timebase to match '
                'the recorded restart and all fields other than those four blade grades to be identical.')


def unchanged(after,before):
    check(list(after)==list(before)==list(prior.PINS),'missing control')
    for p,group in after.items():
        check(list(group)==list(before[p])==list(prior.SLOTS),'missing pair')
        for n,seq in group.items():
            old = before[p][n]
            check(len(seq)==len(old)==3 and seq[1:]==old[1:] and old[0]['primary']
                  and old[0]['blade']==dict(good=False,reason='stale image',authority=False)
                  and dict(seq[0],blade=old[0]['blade'])==old[0],'non-clock change')


def score(pin):
    cfg = plan()
    check(pin==cfg['lock'] and not OUT.exists(),'wrong lock or prior analysis')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    rows = {}
    with (run.optics(),run.route.development(),
          still.wall.eye.channel(*still.trial.first.archive.constants()) as camera):
        check(still.chain.inspect is clock.inspect,'unadjusted image clock')
        for p,group in read(prior.OUT/'predictions.json').items():
            rows[p] = {}
            for n,seq in group.items():
                folder = DATA/p
                d = read(prior.dual.evidence(folder/n,read(folder/'lock.json'),'run.json'))
                with screen.trial.bridge.timeline(d):
                    check(clock.base_step(2)==d[d['recovery']['observed'][-1]]['steps'],'wrong recovery clock')
                    check(clock.base_step(2)+clock.STEPS[5]==d[prior.END]['steps']==534,'different arrival')
                rows[p][n] = prior.grade(p,n,seq,camera)
    unchanged(rows,read(prior.OUT/'scores.json'))
    report = prior.summarize(rows)
    check(cfg==plan(),'changed analysis')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,start=sha(OUT/'start.json'),scores=sha(OUT/'scores.json'),
                                  lock=pin,parent=PARENT))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(sys.argv[1:2]==['--score'] and len(sys.argv)==3,'expected --score and original prediction lock')
    score(sys.argv[2])
