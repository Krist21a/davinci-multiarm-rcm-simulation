"""Four new markerless runs. Bind identical local and wide optics to both acquisition and replay."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import run_phase4_surface_resume_v2 as previous
from run_phase4_surface_resume_v2 import ROOT,DATA,HOME,read,sha,check,surface,trial
import run_phase4_normal_resume_v1 as normal
import phase4_pooled_resume as local
import phase4_pooled_identity as fixed
import run_phase4_stationary_resume_v1 as first
import phase4_approach_resume as history
import phase4_stationary_resume as stationary
import phase4_rim_resume as live

ID = 'phase4_approach_resume_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '866f2509120c229e59cd0fccb954d867dcb921dc7d297c032018840fce195ab4'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def registration():
    cfg = read(SPEC)
    check(sha(first.SPEC)==first.PIN and sha(SPEC)==PIN and cfg['id']==ID and
          all(cfg[k]==v for k,v in read(first.SPEC).items() if k!='id'),'changed closed protocol')
    with patch.multiple(first,SPEC=SPEC,PIN=PIN,ID=ID):
        batch = first.registration()
    check(cfg['approach_parent']==first.ID and read(first.OUT/'lock.json')==trial.live.seal(first.OUT,first.LUA)
          and sha(first.OUT/'lock.json')==sha(HOME/first.ID/'lock.json'),'changed reference trajectory')
    paths = [Path(__file__),Path(first.__file__),first.SPEC,Path(live.__file__)]
    for key in ('approach_parent','approach_baselines','approach_history','approach_screen'):
        directory = Path(cfg[key])/('dual' if key=='approach_parent' else '')
        p = HOME/directory
        v = read(p/'summary.json')
        check(sha(p/'summary.json')==cfg[key+'_pin']==sha(DATA/directory/'summary.json')
              and v['scores']==sha(p/'scores.json')==sha(DATA/directory/'scores.json')
              and v['lock']==sha(p/'lock.json')==sha(DATA/directory/'lock.json') and
              sha(p/'start.json')==read(p/'lock.json')['start'] and not v['qualification'],
              'different eligibility records')
        if key=='approach_parent':
            check(v['bearing_progress'] and v['steps']==2185 and not v['bearing_errors'],'unverified control')
        elif key=='approach_screen':
            check(v['screen'] and v['targets']==2 and not any(t['above_120']['accepted']
                  for t in v['tests'].values()),'unverified sensitivity screen')
        else:
            check(v['screen'] and not v['authority'],'different screening design')
        for src,digest in read(p/'start.json')['inputs'].items():
            check(sha(ROOT/src)==digest,'changed reader')
        paths.extend([p/'summary.json',p/'start.json'])
    for m in (history,history.guard,history.guard.history,stationary,stationary.rays,live.envelope,live.envelope.surface,live.envelope.rim,live.envelope.local):
        paths.append(Path(m.__file__))
    for p in paths:
        key = p.relative_to(ROOT).as_posix()
        check(batch['acquisition_sources'].setdefault(key,sha(p))==sha(p),'changed revision')
    return batch


@contextmanager
def bound():
    with (patch.multiple(trial,ID=ID,SPEC=SPEC,PIN=PIN,OUT=OUT,STAGE=STAGE,LUA=LUA,REPORT=REPORT,
                         worker=worker,registration=registration),
          patch.object(local.control,'loading',local.loading),patch.object(local,'observe',fixed.observe),
          patch.multiple(live,observe=stationary.observe,verify=stationary.verify),
          patch.multiple(surface,Trial=history.Trial,evidence=previous.evidence,measure=history.measure,
                         permit=local.prior.permit)):
        yield


def worker(port,jobs):
    with bound():
        check(trial.OUT==OUT and surface.measure is history.measure and surface.Trial is history.Trial,
              'wrong optical reader in worker')
        return previous.WORKER(port,jobs)


def run(args):
    with bound():
        if args.observe or args.compare or args.score:
            import phase4_approach_resume_audit as audit
            with patch.multiple(audit.parent,predict=audit.predict,score=audit.score,compare=audit.compare):
                trial.run(args)
        else:
            trial.run(args)


if __name__=='__main__':
    parser = trial.pilot.parser()
    parser.description = __doc__
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--collect')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    mode.add_argument('--observe')
    mode.add_argument('--compare')
    run(parser.parse_args())
