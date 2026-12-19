"""Run the paired reserve with an explicit study binding inside each simulator worker."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import run_phase4_right_reserve_v2 as fix
from run_phase4_right_reserve_v2 import prior,ROOT,DATA,HOME,sha,read,check,bridge,reserve,control,Ramp

ID = 'phase4_right_reserve_v3'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'c8930e4160f13e6daa3bf750d70c9d1634fe7a651d126308bc1dd874c4e49838'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
WORKER = prior.worker


def registration():
    cfg = read(SPEC)
    check(sha(fix.SPEC)==fix.PIN and cfg==dict(read(fix.SPEC),id=ID,amendment=cfg['amendment']),
          'changed paired protocol')
    result = fix.REGISTER()
    for p in (Path(__file__),Path(fix.__file__),fix.SPEC,fix.ORIGINAL_SPEC):
        key = p.relative_to(ROOT).as_posix()
        check(result['acquisition_sources'].setdefault(key,sha(p))==sha(p),'conflicting study source')
    return result


@contextmanager
def bound():
    with (patch.multiple(prior,ID=ID,SPEC=SPEC,PIN=PIN,OUT=OUT,STAGE=STAGE,LUA=LUA,REPORT=REPORT,
                         registration=registration,worker=worker),patch.object(reserve,'Ramp',Ramp)):
        yield


def worker(port,jobs):
    with bound():
        check(prior.OUT==OUT and prior.LUA==LUA and prior.reserve.Ramp is Ramp
              and read(OUT/'registration.json')['stage']==ID,'incorrect worker binding')
        return WORKER(port,jobs)


def run(args):
    with bound():
        prior.run(args)


if __name__=='__main__':
    parser = prior.pilot.parser()
    parser.description = __doc__
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--collect')
    mode.add_argument('--predict')
    mode.add_argument('--score')
    mode.add_argument('--observe')
    mode.add_argument('--compare')
    run(parser.parse_args())
