"""Verify the supported arc against the exact six archives and transfer scorer."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_closed_arc_fit as fit
from phase4_closed_arc_fit import ROOT, HOME, read, sha, require, rejected
import phase4_closed_arc_channel as camera

prior = rejected.prior
history = rejected.history


def sources():
    camera.calibration()
    result = read(HOME/'fit.json')
    require(result['start']==sha(HOME/'start.json') and read(HOME/'start.json')==fit.registration()
            and list(result['checks'])==['fit_0','fit_1']
            and all(len(v)==8 and all(x['ok'] and x['error_mm']<.05 for x in v)
                    for v in result['checks'].values()),'unverified calibration')
    files = [Path(__file__),Path(camera.__file__),HOME/'fit.json',HOME/'start.json',Path(rejected.__file__)]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def registration(base,views):
    start,groups = rejected.registration(base,views)
    require(start==read(fit.FAILED/'start.json'),'changed six histories')
    return dict(previous=start,sources=sources(),studies=start['studies']),groups


def replay(action,base,views,out,pin=None):
    with patch.multiple(history,registration=registration,evaluate=rejected.evaluate), \
            patch.object(history.camera,'channel',camera.channel):
        if action=='predict':
            history.predict(base,views,out)
        elif action=='score':
            history.score(base,views,out,pin)
        else:
            require(action=='verify','unknown operation')
            return history.verify(base,views,out,pin)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    for key in ('base','views','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    replay(args.action,args.base,args.views,args.out,args.pin)
