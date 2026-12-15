"""Apply the same complete closed-WORK audit to the measured surface revision."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_closed_surface_fit as fit
from phase4_closed_surface_fit import HOME, ROOT, prior, read, sha, require
import phase4_closed_surface_channel as camera

FIT = '919d9b4b26ec9abb0b1676c5286000ee00012850dcbb9c0f634b60879208c989'
ORIGINAL = prior.registration
MEASURE = prior.measure


def sources():
    frozen = read(HOME/'fit.json')
    geometry = camera.calibration()
    require(sha(HOME/'fit.json')==FIT and read(HOME/'start.json')==fit.registration()
            and sha(HOME/'start.json')==frozen['start'] and sha(HOME/'geometry.json')==camera.PIN==frozen['geometry']
            and geometry['profile']==prior.camera.calibration() and geometry['rim']==fit.rim.calibration(),
            'changed transfer')
    files = [Path(__file__),Path(camera.__file__),HOME/'fit.json',HOME/'geometry.json',HOME/'start.json']
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def registration(base,views):
    old,groups = ORIGINAL(base,views)
    require(old==read(fit.FAILED/'start.json'),'changed historical inputs')
    return dict(fit=FIT,previous=old,sources=sources()),groups


def measure(slot,key,rec,tcp,nodes,axes,prefix):
    row = MEASURE(slot,key,rec,tcp,nodes,axes,prefix)
    if row['correct']:
        result = rec['result']
        chart = result['chart']
        profile = result['profile']
        row.update(hidden=profile['hidden'],samples=profile['samples'],surface=chart['samples'],
                   local_mm=chart['local_mm'],depth_check_mm=chart['depth_check_mm'],rms=profile['rms'])
    return row


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    for key in ('base','views','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    with patch.multiple(prior,registration=registration,measure=measure), \
         patch.object(prior.camera,'channel',camera.channel):
        if args.action=='predict':
            prior.predict(args.base,args.views,args.out)
        else:
            prior.score(args.base,args.views,args.out,args.pin)
