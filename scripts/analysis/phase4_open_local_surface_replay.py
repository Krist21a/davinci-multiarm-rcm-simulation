"""Apply the same optical replay and scoring to the local surface estimate."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_open_local_surface_fit as fit
from phase4_open_local_surface_fit import ROOT, HOME, read, sha, require, prior, trial
import phase4_open_local_surface_channel as camera

ORIGINAL = prior.registration


def sources():
    camera.calibration()
    require(read(HOME/'start.json')==fit.registration()
            and sha(HOME/'start.json')==read(HOME/'fit.json')['start'],'modified calibration')
    files = [Path(__file__),Path(camera.__file__),HOME/'fit.json',HOME/'start.json',
             Path(prior.__file__),Path(trial.__file__)]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def registration(base,views):
    start,groups = ORIGINAL(base,views)
    require(start==read(fit.FAILED/'start.json'),'changed earlier shutters')
    return dict(previous=start,sources=sources(),fit=camera.PIN),groups


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    for key in ('base','views','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    if args.action=='predict':
        # Only the process launcher changes. Do not replace the archived calibration verifier.
        with patch.object(prior,'registration',registration),patch.object(prior.camera,'channel',camera.channel):
            prior.predict(args.base,args.views,args.out)
    else:
        with patch.object(trial,'registration',registration):
            trial.score(args.base,args.views,args.out,args.pin)
