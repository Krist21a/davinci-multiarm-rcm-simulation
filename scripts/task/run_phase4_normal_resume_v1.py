"""Paired markerless development run for the missing-only open arrival."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import run_phase4_surface_resume_v2 as previous
from run_phase4_surface_resume_v2 import ROOT,DATA,HOME,read,sha,check,surface,trial
import phase4_normal_resume as local

ID = 'phase4_normal_resume_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'b933a4f83cbcfb9468aa3e144a7db3724d16f10edd9c8a38df601812f099873c'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def registration():
    cfg = read(SPEC)
    check(sha(previous.SPEC)==previous.PIN and sha(SPEC)==PIN and cfg['id']==ID and
          cfg['normal_parent']==previous.ID and all(cfg[k]==v for k,v in read(previous.SPEC).items() if k!='id'),
          'different open protocol')
    batch = previous.REGISTER()
    parent = previous.OUT
    check(read(parent/'registration.json')==read(HOME/previous.ID/'registration.json') and
          read(parent/'lock.json')==trial.live.seal(parent,previous.LUA) and
          sha(parent/'lock.json')==sha(HOME/previous.ID/'lock.json'),'different physical controls')
    rows,paths = [],[]
    for key in ('normal_parent','normal_screen','normal_challenge'):
        directory = Path(cfg[key])/('dual' if key=='normal_parent' else '')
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
    old,study,challenge = rows
    check(old['steps']==2015 and old['stationary_verified']==2 and old['exact_third']==0 and
          list(study['groups'])==list(local.normal.MODES) and all(x['screen'] and x['joint']==6
          for x in study['groups'].values()) and challenge['screen'] and
          all(not x['qualification'] for x in rows),'incomplete development checks')
    modules = (previous,local,local.normal,local.normal.fit,local.normal.matched,
               local.normal.matched.base,local.eye.contour,local.eye,local.repeat)
    for path in [Path(__file__),previous.PRIOR_SPEC,previous.SPEC,*(Path(m.__file__) for m in modules),*paths]:
        key = path.relative_to(ROOT).as_posix()
        check(batch['acquisition_sources'].setdefault(key,sha(path))==sha(path),'changed open reader')
    return batch


@contextmanager
def bound():
    with (patch.multiple(trial,ID=ID,SPEC=SPEC,PIN=PIN,OUT=OUT,STAGE=STAGE,LUA=LUA,REPORT=REPORT,
                         worker=worker,registration=registration),
          patch.multiple(surface,evidence=previous.evidence,measure=local.measure,permit=local.permit)):
        yield


def worker(port,jobs):
    with bound():
        check(trial.OUT==OUT and surface.measure is local.measure and surface.permit is local.permit,
              'wrong optical reader in worker')
        return previous.WORKER(port,jobs)


def run(args):
    with bound():
        if args.observe or args.compare or args.score:
            import phase4_normal_resume_audit as audit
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
