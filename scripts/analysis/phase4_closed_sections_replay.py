"""Recheck the same closed images and current goals under the revised support rule."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_closed_surface_replay as surface
from phase4_closed_surface_replay import ROOT, prior, read, sha, require
import phase4_closed_sections as camera

ID = 'phase4_closed_sections_v1'
SPEC = ROOT/'config/learn'/(ID+'.json')
FAILED = ROOT/'validation/task/phase4_closed_surface_transfer_v1'


def sources():
    plan = read(SPEC)
    summary = read(FAILED/'summary.json')
    require(plan['id']==ID and sha(FAILED/'summary.json')==plan['failure'] and not summary['passed']
            and sha(FAILED/'scores.json')==summary['scores'] and sha(FAILED/'lock.json')==summary['lock']
            and sha(FAILED/'start.json')==read(FAILED/'lock.json')['start']
            and plan['fit']==surface.FIT and read(FAILED/'start.json')['sources']==surface.sources(),
            'prior rejection or calibration changed')
    files = [Path(__file__),Path(camera.__file__),SPEC,
             *[FAILED/(k+'.json') for k in ('start','lock','scores','summary')]]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def registration(base,views):
    old,groups = surface.registration(base,views)
    require(old==read(FAILED/'start.json'),'changed inputs')
    return dict(previous=old,protocol=read(SPEC),sources=sources()),groups


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    for key in ('base','views','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    with patch.multiple(prior,registration=registration,measure=surface.measure), \
         patch.object(prior.camera,'channel',camera.channel):
        if args.action=='predict':
            prior.predict(args.base,args.views,args.out)
        else:
            prior.score(args.base,args.views,args.out,args.pin)
