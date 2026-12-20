"""Four new markerless runs. Bind identical local and wide optics to both acquisition and replay."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import run_phase4_surface_resume_v2 as previous
from run_phase4_surface_resume_v2 import ROOT,DATA,HOME,read,sha,check,surface,trial
import run_phase4_normal_resume_v1 as normal
import phase4_pooled_resume as local
import phase4_pooled_identity as fixed
import run_phase4_pooled_resume_v1 as first

ID = 'phase4_pooled_resume_v2'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'b728bec043520bb75af1150b15fb7d104615f550645bdb1fa445e9f5b55d1ea7'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def registration():
    cfg = read(SPEC)
    check(sha(first.SPEC)==first.PIN and sha(SPEC)==PIN and cfg['id']==ID and
          all(cfg[k]==v for k,v in read(first.SPEC).items() if k!='id'),'changed closed protocol')
    with patch.multiple(first,SPEC=SPEC,PIN=PIN,ID=ID):
        batch = first.registration()
    for p in (Path(__file__),Path(fixed.__file__),first.SPEC):
        key = p.relative_to(ROOT).as_posix()
        check(batch['acquisition_sources'].setdefault(key,sha(p))==sha(p),'changed revision')
    return batch


@contextmanager
def bound():
    with (patch.multiple(trial,ID=ID,SPEC=SPEC,PIN=PIN,OUT=OUT,STAGE=STAGE,LUA=LUA,REPORT=REPORT,
                         worker=worker,registration=registration),
          patch.object(local.control,'loading',local.loading),patch.object(local,'observe',fixed.observe),
          patch.multiple(surface,Trial=local.Trial,evidence=previous.evidence,measure=fixed.measure,
                         permit=local.prior.permit)):
        yield


def worker(port,jobs):
    with bound():
        check(trial.OUT==OUT and surface.measure is fixed.measure and surface.Trial is local.Trial,
              'wrong optical reader in worker')
        return previous.WORKER(port,jobs)


def run(args):
    with bound():
        if args.observe or args.compare or args.score:
            import phase4_pooled_resume_audit as audit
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
