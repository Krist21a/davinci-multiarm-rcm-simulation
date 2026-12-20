"""Registered large-relaxation trials with a preselected final rim measurement."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import run_phase4_passive_resume_v1 as baseline
from run_phase4_passive_resume_v1 import ROOT,DATA,HOME,read,sha,check,surface,trial
import phase4_rim_return as optical

ID = 'phase4_rim_return_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '056426d20db3c730845bb20072705c6f3c4c716c8e1f54dbc59cab6429b4810f'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'


def registration():
    cfg = read(SPEC)
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['endpoint_parent']==baseline.ID and
          sha(baseline.SPEC)==baseline.PIN and all(cfg[k]==v for k,v in read(baseline.SPEC).items()
          if k!='id'),'different passive protocol')
    with patch.multiple(baseline,SPEC=SPEC,PIN=PIN,ID=ID):
        batch = baseline.registration()
    check(sha(baseline.OUT/'lock.json')==cfg['endpoint_physical']==sha(HOME/baseline.ID/'lock.json')
          and read(baseline.OUT/'lock.json')==trial.live.seal(baseline.OUT,baseline.LUA),
          'changed passive trajectories')
    paths = [Path(__file__),Path(baseline.__file__),baseline.SPEC,Path(optical.__file__),
             optical.WORKER,optical.VISIBILITY,Path(optical.transfer.__file__)]
    for key in ('endpoint_parent','endpoint_screen'):
        directory = Path(cfg[key])/('dual' if key=='endpoint_parent' else '')
        p = HOME/directory
        v = read(p/'summary.json')
        check(sha(p/'summary.json')==cfg[key+'_pin']==sha(DATA/directory/'summary.json')
              and v['scores']==sha(p/'scores.json')==sha(DATA/directory/'scores.json')
              and v['lock']==sha(p/'lock.json')==sha(DATA/directory/'lock.json')
              and sha(p/'start.json')==read(p/'lock.json')['start']==sha(DATA/directory/'start.json')
              and not v['qualification'],'different eligibility records')
        if key=='endpoint_parent':
            check(v['passive_progress'] and v['passive_verified']==4 and v['reviewed']==2
                  and v['steps']==2331 and not v['verified'] and not v['off_axis'],'different reference')
        else:
            check(v['selected']==cfg['endpoint_method']=='rim' and v['methods']['rim']['passed']
                  and v['shots']==97 and not v['authority'],'different endpoint screen')
        for src,digest in read(p/'start.json')['inputs'].items():
            check(sha(ROOT/src)==digest,'changed source')
        paths.extend([p/'summary.json',p/'start.json'])
    sources = batch['acquisition_sources']
    for p in paths:
        key = p.relative_to(ROOT).as_posix()
        check(sources.setdefault(key,sha(p))==sha(p),'conflicting registered version')
    return batch


@contextmanager
def bound():
    with (baseline.bound(),optical.development(),
          patch.multiple(trial,ID=ID,SPEC=SPEC,PIN=PIN,OUT=OUT,STAGE=STAGE,LUA=LUA,REPORT=REPORT,
                         worker=worker,registration=registration)):
        yield


def worker(port,jobs):
    with bound():
        check(trial.OUT==OUT and surface.Trial is baseline.new.Trial and optical.terminal.active is optical.active,
              'different optical or physical worker')
        return baseline.previous.WORKER(port,jobs)


def run(args):
    with bound():
        if args.observe or args.compare or args.score:
            import phase4_rim_return_audit as audit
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
