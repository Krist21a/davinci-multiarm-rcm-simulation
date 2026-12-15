"""Repeat the sealed passive motion with shutters at 30, 38 and 46 of each 53-step hold."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import run_phase4_sag_hold as base
from run_phase4_sag_hold import DATA, ROOT, KEYS, SLOTS, read, sha, check

ID = 'phase4_sag_refresh_v1'
OUT = DATA/ID
STAGE = DATA/(ID+'_stage')
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'f6d1740369590df2e98f34c95edc93c9eaa5f840629b92a202a687aabd02e7fe'
PREVIOUS, ORIGINAL = base.HOME, base.OUT
parent_registration = base.registration


def registration():
    protocol = read(SPEC)
    first = PREVIOUS/'estimates/summary.json'
    second = HOME.parent/'phase4_sag_forecast_v1/summary.json'
    check(sha(SPEC) == PIN and protocol['id'] == ID and protocol['hold_ticks'] == [30,38,46]
          and protocol['follow_ticks'] == 7 and protocol['n'] == len(SLOTS) == 2
          and sha(first) == protocol['hold'] and sha(second) == protocol['forecast']
          and read(second)['parent'] == protocol['hold'] and not read(first)['passed']
          and not read(second)['passed'] and read(first)['spatial'] == 18, 'wrong timing comparison')
    start, batch = parent_registration()
    previous = read(PREVIOUS/'start.json')
    check(start['preloads'] == previous['preloads'] and start['references'] == previous['references']
          and start['protocol'] == protocol and read(first)['capture'] == sha(PREVIOUS/'finish.json')
          and read(PREVIOUS/'finish.json')['start'] == sha(PREVIOUS/'start.json'), 'wrong preparation')
    files = [Path(__file__), first, second, PREVIOUS/'start.json', PREVIOUS/'finish.json',
             ROOT/'scripts/analysis/phase4_sag_hold.py', ROOT/'scripts/analysis/phase4_sag_refresh.py']
    start['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return start, batch


@contextmanager
def layout():
    with patch.multiple(base, SPEC=SPEC, PIN=PIN, OUT=OUT, STAGE=STAGE, HOME=HOME,
                        registration=registration):
        yield


if __name__ == '__main__':
    with layout():
        base.run(base.pilot.parser().parse_args())
