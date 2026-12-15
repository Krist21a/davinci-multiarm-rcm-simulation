"""Recheck the shared height intercept with a bounded solve on the original shutters."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_open_local_surface_replay as local
from phase4_open_local_surface_replay import ROOT, read, sha, require, trial
import phase4_open_convergence as sensor

ID = 'phase4_open_convergence_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/learn'/(ID+'.json')
FAILED = HOME.parent/'phase4_open_local_surface_transfer_v1'


def registration():
    plan = read(SPEC)
    previous = local.fit.registration()
    result = read(FAILED/'summary.json')
    require(plan['id']==ID and plan['prior']==sha(FAILED/'summary.json') and not result['passed']
            and sha(FAILED/'scores.json')==result['scores'] and sha(FAILED/'lock.json')==result['lock']
            and sha(FAILED/'start.json')==read(FAILED/'lock.json')['start']
            and read(FAILED/'start.json')['sources']==local.sources(),'changed transfer')
    files = [SPEC,Path(__file__),Path(sensor.__file__),Path(local.__file__),
             *[FAILED/(k+'.json') for k in ('start','lock','scores','summary')]]
    return dict(protocol=plan,previous=previous,inputs=previous['inputs'],frames=previous['frames'],
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def calibrate(views,out):
    start = registration()
    with patch.object(trial.fit,'registration',lambda:start),patch.object(trial.fit.camera,'surface',sensor.surface):
        trial.fit.calibrate(views,out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--views',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    calibrate(args.views,args.out)
