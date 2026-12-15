"""Repeat the locked paired diagnostic with far-plane censoring only."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_stationary_replay as prior
from phase4_stationary_replay import ROOT, require, sha, read, summarize
import phase4_stationary_far as sensor

ID = 'phase4_stationary_far_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/learn'/(ID+'.json')
REGISTER = prior.register


def register(base):
    earlier = REGISTER(base)
    plan = read(SPEC)
    failed = read(prior.HOME/'summary.json')
    require(plan['id']==ID and plan['source']==prior.ID and plan['rejection']==sha(prior.HOME/'summary.json')
            and not failed['measurement_passed'] and failed['digests']==0
            and read(prior.HOME/'start.json')==earlier
            and sha(prior.HOME/'start.json')==read(prior.HOME/'lock.json')['start']
            and sha(prior.HOME/'lock.json')==failed['lock'] and sha(prior.HOME/'scores.json')==failed['scores'],
            'missing rejection')
    files = [SPEC,Path(sensor.__file__),Path(__file__),prior.HOME/'summary.json',prior.HOME/'scores.json']
    return dict(previous=earlier,protocol=plan,groups=earlier['groups'],
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def run(action,base,out,pin=None):
    with patch.object(prior,'register',register),patch.object(prior.sensor,'combine',sensor.combine):
        if action=='predict':
            return prior.predict(base,out)
        if action=='score':
            return prior.score(base,out,pin)
        require(action=='verify','unexpected action')
        return prior.verify(base,out,pin)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    for key in ('base','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    run(args.action,args.base,args.out,args.pin)
