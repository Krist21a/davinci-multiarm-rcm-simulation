"""Same reserve study with one numerical correction before the first unequal waypoint."""
from pathlib import Path
from unittest.mock import patch

import run_phase4_right_reserve_v1 as prior
from run_phase4_right_reserve_v1 import ROOT,DATA,HOME,sha,read,check,bridge,reserve,control

ID = 'phase4_right_reserve_v2'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '367d09e0120e675e9e14d063ca5a84ffc97135701b95403169c3e54d006a5f18'
OUT,STAGE = DATA/ID,DATA/(ID+'_stage')
LUA = OUT/'combined.lua'
REPORT = OUT/'audit'
REGISTER = prior.registration
ORIGINAL_SPEC,ORIGINAL_PIN = prior.SPEC,prior.PIN


class Ramp(reserve.Ramp):
    def _pair(self,step,instant):
        if ('reserve' not in self.trial.data['recovery'] and abs(self.recovered-.0012)<=1.e-12
                and abs(step-.0001)<=1.e-15):
            # These two totals count the same signed motion using waypoints and substeps.
            # Match the original smooth-ramp consistency test. Never align physical poses.
            check(not self.failed and not self.motor.failed and self.snapshot()==instant
                  and self.injected and abs(self.total-self.motor.total)<1.e-12,'unmatched actuator ledger')
            self.total = self.motor.total
        return super()._pair(step,instant)


def registration():
    original = read(ORIGINAL_SPEC)
    cfg = read(SPEC)
    check(sha(ORIGINAL_SPEC)==ORIGINAL_PIN and cfg==dict(original,id=ID,amendment=cfg['amendment']),
          'changed intervention')
    result = REGISTER()
    for p in (Path(__file__),ORIGINAL_SPEC):
        key = p.relative_to(ROOT).as_posix()
        check(result['acquisition_sources'].setdefault(key,sha(p))==sha(p),'conflicting intervention')
    return result


def run(args):
    with (patch.multiple(prior,ID=ID,SPEC=SPEC,PIN=PIN,OUT=OUT,STAGE=STAGE,LUA=LUA,REPORT=REPORT,
                         registration=registration),patch.object(reserve,'Ramp',Ramp)):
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
