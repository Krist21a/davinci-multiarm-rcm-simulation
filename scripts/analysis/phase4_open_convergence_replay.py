"""Replay the bounded same-image solve without changing the original physical scorer."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_open_convergence_fit as fit
from phase4_open_convergence_fit import ROOT, HOME, read, sha, require, local, trial
import phase4_open_convergence_channel as camera

MEASURE = trial.measure


def sources():
    camera.calibration()
    require(read(HOME/'start.json')==fit.registration()
            and sha(HOME/'start.json')==read(HOME/'fit.json')['start'],'modified calibration')
    files = [Path(__file__),Path(camera.__file__),HOME/'fit.json',HOME/'start.json',
             Path(local.__file__),Path(trial.__file__)]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def registration(base,views):
    start,groups = local.registration(base,views)
    require(start==read(fit.FAILED/'start.json'),'changed views')
    return dict(previous=start,sources=sources(),fit=camera.PIN),groups


def measure(slot,key,rec,tcp,nodes,axis,station,offset):
    row = MEASURE(slot,key,rec,tcp,nodes,axis,station,offset)
    if row['observed']:
        m = rec['result']['material']
        require(3<=m['iterations']<=8 and len(m['last_changes_mm'])==2
                and max(map(abs,m['last_changes_mm']))<.010,'invalid convergence')
        row.update(iterations=m['iterations'],last_changes_mm=m['last_changes_mm'],near=m['close'],
                   local_scatter_mm=m['local_scatter_mm'],inner=m['inner']['support'])
    return row


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    for key in ('base','views','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    if args.action=='predict':
        with patch.object(local.prior,'registration',registration),patch.object(
                local.prior.camera,'channel',camera.channel):
            local.prior.predict(args.base,args.views,args.out)
    else:
        with patch.multiple(trial,registration=registration,measure=measure):
            trial.score(args.base,args.views,args.out,args.pin)
