"""Four new markerless runs. Bind identical local and wide optics to both acquisition and replay."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import run_phase4_surface_resume_v2 as previous
from run_phase4_surface_resume_v2 import ROOT,DATA,HOME,read,sha,check,surface,trial
import run_phase4_normal_resume_v1 as normal
import phase4_pooled_resume as local
import phase4_pooled_identity as fixed
import run_phase4_sites_resume_v1 as first
import phase4_passive_resume as new
import phase4_approach_resume as history
import phase4_stationary_resume as stationary
import phase4_rim_resume as live

ID = 'phase4_passive_resume_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '3bc94faf424b7f4b268ba0801074b26e4096d077c9f72a5615d847a63346187c'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def registration():
    cfg = read(SPEC)
    check(sha(first.SPEC)==first.PIN and sha(SPEC)==PIN and cfg['id']==ID and
          all(cfg[k]==v for k,v in read(first.SPEC).items() if k!='id'),'changed closed protocol')
    with patch.multiple(first,SPEC=SPEC,PIN=PIN,ID=ID):
        batch = first.registration()
    check(cfg['passive_parent']==first.ID and read(first.OUT/'lock.json')==trial.live.seal(first.OUT,first.LUA)
          and sha(first.OUT/'lock.json')==sha(HOME/first.ID/'lock.json'),'changed reference trajectory')
    paths = [Path(__file__),Path(first.__file__),first.SPEC,Path(live.__file__)]
    for key in ('passive_parent','passive_challenge','passive_screen'):
        directory = Path(cfg[key])/('dual' if key=='passive_parent' else '')
        p = HOME/directory
        v = read(p/'summary.json')
        check(sha(p/'summary.json')==cfg[key+'_pin']==sha(DATA/directory/'summary.json')
              and v['scores']==sha(p/'scores.json')==sha(DATA/directory/'scores.json')
              and v['lock']==sha(p/'lock.json')==sha(DATA/directory/'lock.json') and
              sha(p/'start.json')==read(p/'lock.json')['start'] and not v['qualification'],
              'different eligibility records')
        if key=='passive_parent':
            check(v['sites_progress'] and v['steps']==2329 and v['sites_verified']==4
                  and not v['sites_errors'] and v['fourth']==2 and not v['verified'],'different baseline')
        elif key=='passive_screen':
            check(v['screen'] and v['controls']==113 and v['supported']==2 and not v['misses']
                  and not v['authority'],'different joint screen')
        else:
            check(v['groups']['pull']['n']==50 and v['groups']['pull']['full_misses']==1
                  and not v['authority'],'missing counterexample')
        for src,digest in read(p/'start.json')['inputs'].items():
            check(sha(ROOT/src)==digest,'changed reader')
        paths.extend([p/'summary.json',p/'start.json'])
    for m in (new,new.old,new.banks,new.banks.rays,new.banks.ray,new.banks.bank,new.terminal,
              history,history.guard,history.guard.history,stationary,stationary.rays,live.envelope,live.envelope.surface,live.envelope.rim,live.envelope.local):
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
          patch.multiple(surface,Trial=new.Trial,evidence=previous.evidence,measure=new.measure,
                         permit=local.prior.permit)):
        yield


def worker(port,jobs):
    with bound():
        check(trial.OUT==OUT and surface.measure is new.measure and surface.Trial is new.Trial,
              'wrong optical reader in worker')
        return previous.WORKER(port,jobs)


def run(args):
    with bound():
        if args.observe or args.compare or args.score:
            import phase4_passive_resume_audit as audit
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
