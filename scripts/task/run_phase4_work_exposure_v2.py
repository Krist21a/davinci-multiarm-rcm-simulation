"""Isolate the camera guard from RemoteAPIClient's assignment to __main__.require."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import run_phase4_work_exposure as camera
from run_phase4_work_exposure import (ROOT, DATA, SLOTS, KEYS, PHASES, validate_clock, read, sha,
                                      cross, fast, pair, refresh, entry, sag, write, require as ensure)

ID = 'phase4_work_exposure_v2'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '4d4b7f42d7bb5c246adac66af83e884f545bd3522d76b6546f3d090336c29e7a'
HOME = ROOT/'validation/task'/ID
OUT = DATA/ID
STAGE = DATA/(ID+'_stage')
FIRST = camera.OUT
ORIGINAL = camera.SPEC
register_original = camera.registration


@contextmanager
def revision():
    with patch.multiple(camera, ID=ID, SPEC=SPEC, PIN=PIN, OUT=OUT, STAGE=STAGE, HOME=HOME,
                        registration=registration):
        yield


def registration():
    cfg = read(SPEC)
    failed = cfg['recovery']
    ensure(sha(SPEC) == PIN and sha(ORIGINAL) == failed['plan']
           and cfg == dict(read(ORIGINAL),id=ID,recovery=failed), 'changed passive protocol')
    folder = FIRST/SLOTS[0]
    result,log = read(folder/'result.json'),read(folder/'run.json')
    ensure(sha(FIRST/'start.json') == failed['start'] and sha(folder/'result.json') == failed['result']
           and sha(folder/'run.json') == failed['run'] == result['run_sha256']
           and result['outcome'] == 'infrastructure_error' and 'RemoteAPIClient.require()' in result['error']
           and log['captures'] == {} and log['stops'] == [] and log['closures'] == 0
           and not (folder/'shadow').exists() and not (FIRST/SLOTS[1]).exists()
           and not (FIRST/'finish.json').exists(), 'unexpected first exposure')
    with revision():
        start,batch = register_original()
    prior = read(FIRST/'start.json')
    ensure(prior['protocol'] == read(ORIGINAL) and prior['preloads'] == start['preloads']
           and all(sha(ROOT/k) == v for k,v in prior['sources'].items()), 'changed failed attempt')
    for p in (ORIGINAL,Path(__file__)):
        start['sources'][p.relative_to(ROOT).as_posix()] = sha(p)
    return start,batch


@contextmanager
def layout(registered):
    with revision(), camera.layout(registered):
        yield


def verify(pin):
    with revision():
        return camera.verify(pin)


if __name__ == '__main__':
    with revision():
        camera.run(camera.base.pilot.parser().parse_args())
