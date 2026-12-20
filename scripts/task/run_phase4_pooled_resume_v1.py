"""Four new markerless runs. Bind identical local and wide optics to both acquisition and replay."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import run_phase4_surface_resume_v2 as previous
from run_phase4_surface_resume_v2 import ROOT,DATA,HOME,read,sha,check,surface,trial
import run_phase4_normal_resume_v1 as normal
import phase4_pooled_resume as local

ID = 'phase4_pooled_resume_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '296952a40da2b93ad5b365255024bab57a2abb92f9889344ec561ba72ce1707a'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def registration():
    cfg = read(SPEC)
    check(sha(normal.SPEC)==normal.PIN and sha(SPEC)==PIN and cfg['id']==ID and
          cfg['return_parent']==normal.ID and all(cfg[k]==v for k,v in read(normal.SPEC).items() if k!='id'),
          'changed reference')
    batch = normal.registration()
    parent = normal.OUT
    check(read(parent/'registration.json')==read(HOME/normal.ID/'registration.json') and
          read(parent/'lock.json')==trial.live.seal(parent,normal.LUA) and
          sha(parent/'lock.json')==sha(HOME/normal.ID/'lock.json'),'changed controls')
    rows,paths = [],[]
    for key in ('return_parent','return_screen','return_calibration'):
        directory = Path(cfg[key])/('dual' if key=='return_parent' else '')
        p = HOME/directory
        v = read(p/'summary.json')
        check(sha(p/'summary.json')==cfg[key+'_pin']==sha(DATA/directory/'summary.json') and
              v['scores']==sha(p/'scores.json')==sha(DATA/directory/'scores.json') and
              v['lock']==sha(p/'lock.json')==sha(DATA/directory/'lock.json') and
              sha(p/'start.json')==read(p/'lock.json')['start'],'different eligibility records')
        for src,digest in read(p/'start.json')['inputs'].items():
            check(sha(ROOT/src)==digest,'changed reader')
        paths.extend([p/'summary.json',p/'start.json'])
        rows.append(v)
    old,study,calibration = rows
    check(old['steps']==2121 and old['arrival_progress'] and old['exact_third']==2 and study['screen']
          and study['groups']['all']['results']['joint']['false']==0 and
          study['groups']['reserved']['results']['candidate']['positive']==2 and
          cfg['return_models']==read(paths[-1])['models'] and calibration['groups']['all']['n']==24 and
          not any(v['qualification'] for v in rows),'incomplete development checks')
    modules = (normal,local,local.optics,local.optics.bank,local.optics.eye,local.optics.peak,
               local.optics.agreement,local.witness,local.signed)
    for path in [Path(__file__),normal.SPEC,*(Path(m.__file__) for m in modules),*paths]:
        key = path.relative_to(ROOT).as_posix()
        check(batch['acquisition_sources'].setdefault(key,sha(path))==sha(path),'changed closed reader')
    check(batch['stage']==ID and batch['binding']['dual_confirmation']==cfg,'wrong acquisition')
    return batch


@contextmanager
def bound():
    with (patch.multiple(trial,ID=ID,SPEC=SPEC,PIN=PIN,OUT=OUT,STAGE=STAGE,LUA=LUA,REPORT=REPORT,
                         worker=worker,registration=registration),
          patch.object(local.control,'loading',local.loading),
          patch.multiple(surface,Trial=local.Trial,evidence=previous.evidence,measure=local.measure,
                         permit=local.prior.permit)):
        yield


def worker(port,jobs):
    with bound():
        check(trial.OUT==OUT and surface.measure is local.measure and surface.Trial is local.Trial,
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
