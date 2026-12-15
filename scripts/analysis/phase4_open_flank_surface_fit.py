"""Recheck one height intercept using extended flanks on the two original preparations."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_open_surface_recovery as recovery
from phase4_open_surface_recovery import trial, ROOT, read, sha, require
import phase4_open_flank_surface as sensor

ID = 'phase4_open_flank_surface_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/learn'/(ID+'.json')
FAILED = HOME.parent/'phase4_open_surface_transfer_v1'
PREVIOUS = trial.fit.registration


def registration():
    plan = read(SPEC)
    previous = PREVIOUS()
    result = read(FAILED/'summary.json')
    lock = read(FAILED/'lock.json')
    require(plan['id']==ID and plan['prior']==sha(FAILED/'summary.json') and not result['passed']
            and sha(FAILED/'scores.json')==result['scores'] and sha(FAILED/'lock.json')==result['lock']
            and sha(FAILED/'start.json')==lock['start'] and sha(FAILED/'recovery.json')==lock['recovery']
            and read(FAILED/'recovery.json')==recovery.correction()
            and read(FAILED/'start.json')['sources']==trial.sources(),'changed previous results')
    files = [SPEC,Path(__file__),Path(sensor.__file__),Path(recovery.__file__),
             *[FAILED/(k+'.json') for k in ('start','lock','scores','summary','recovery')]]
    return dict(protocol=plan,previous=previous,inputs=previous['inputs'],frames=previous['frames'],
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def calibrate(views,out):
    # The earlier registration verifies the original modules. Keep it bound during its own checks.
    start = registration()
    with patch.object(trial.fit,'registration',lambda:start),patch.object(sensor.original,'fit',sensor.fit):
        trial.fit.calibrate(views,out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--views',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    calibrate(args.views,args.out)
