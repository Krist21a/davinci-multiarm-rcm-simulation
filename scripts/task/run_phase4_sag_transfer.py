"""Transfer the registered, closed bilateral excursion to the other unconfined WORK station."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import run_phase4_sag_entry as original
from run_phase4_sag_entry import DATA,ROOT,check,read,sha,pilot

ID = 'phase4_sag_transfer_v1'
OUT = DATA/ID
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/task'/(ID+'.json')
STAGE = DATA/(ID+'_stage')
PIN = '794286ced6db88f449a11e86aabf82080b69e0731cdc0dd6b8e356f3eacabbf5'
SLOT = 'view_7'
RANGE = HOME.parent/'phase4_entry_range_v1'
CURVE = HOME.parent/'phase4_bent_entry_v1'


def registration():
    check(sha(SPEC)==PIN,'changed transfer plan')
    spec = read(SPEC)
    start,batch = original.registration()
    source = start['protocol']
    common = ('qualification_plan','prior','reference','steps_um','ticks_per_ramp','settle','large_mm')
    ref = original.prior.VIEWS/SLOT/'result.json'
    preload = read(ref)['preload_sha256']
    check(all(source[k]==spec[k] for k in common) and spec['id']==ID and spec['slot']==SLOT
          and batch['probes'][SLOT]['band'] is None and batch['probes'][SLOT]['yaw_deg']==2.9
          and preload==spec['preload'] and preload!=start['preload'] and source['seed']!=spec['seed'],
          'different pose or same preparation')
    prior = RANGE/'summary.json'
    failed = original.HOME/'estimates/summary.json'
    curve = CURVE/'estimates/summary.json'
    check(sha(prior)==spec['range'] and read(prior)['passed'] and read(prior)['retrospective']
          and not read(prior)['online'] and spec['depth']==sha(RANGE/'calibration.json')
          and sha(failed)==spec['deflection'] and sha(curve)==spec['curve']
          and not read(failed)['passed'] and not read(curve)['passed'],'changed precedents')
    files = (Path(__file__),SPEC,prior,curve,failed,RANGE/'calibration.json',RANGE/'start.json',
             CURVE/'optical/start.json',ROOT/'scripts/vision/phase4_entry_direction.py')
    sources = dict(start['sources'])
    for path in (RANGE/'start.json',CURVE/'optical/start.json'):
        check(sha(path)==read(path.parent/'lock.json')['start'],'broken seal')
        sources.update(read(path)['sources'])
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check(all(sha(ROOT/p)==h for p,h in sources.items()),'changed source')
    return dict(start,protocol=spec,sources=sources,preload=preload,reference=sha(ref)),batch


@contextmanager
def layout():
    with patch.multiple(original,ID=ID,SPEC=SPEC,SLOT=SLOT,OUT=OUT,STAGE=STAGE,HOME=HOME,PIN=PIN):
        yield


def run(args):
    fixture = registration()
    with layout(),patch.object(original,'registration',return_value=fixture):
        original.run(args)


if __name__=='__main__':
    run(pilot.parser().parse_args())
