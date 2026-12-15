"""Lock both historical WORK replays before applying the unchanged mechanical auditor."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import phase4_open_flank_fit as fit
from phase4_open_flank_fit import HOME, ROOT, previous, read, sha, require, write
import phase4_open_flank_channel as camera

FIT = '6853db56238aabe3692c0aacf51c3b974df2304ff05d2bbb6279c66e585fa2f0'
PILOTS = {
    previous.trial.HOME.name: 'phase4_open_flanks_projected_v1',
    previous.trial.pilot.HOME.name: 'phase4_open_flanks_medial_v1',
}


def setup(root):
    registration = fit.registration()
    pins = registration['protocol']['pilots']
    require(root.name in PILOTS and list(pins)==list(PILOTS), 'unregistered pilot')
    record = read(HOME/'fit.json')
    require(sha(HOME/'fit.json')==FIT and sha(HOME/'geometry.json')==camera.PIN==record['geometry']
            and sha(HOME/'start.json')==record['start'] and read(HOME/'start.json')==registration,
            'changed calibration')
    pilot = previous.trial.pilot
    study = previous.trial if root.name==previous.trial.HOME.name else pilot
    summary = read(study.HOME/'summary.json')
    reg = read(study.PLAN)
    require(sha(study.HOME/'summary.json')==pins[root.name]==sha(root/'pilot/summary.json')
            and sha(study.PLAN)==summary['schedule'] and summary['passed']
            and all(sha(ROOT/f)==v for f,v in reg['sources'].items()), 'changed pilot')
    args = SimpleNamespace(out=root,pin=summary['schedule'])
    require(pilot.verify(args,reg,'pilot',None)==summary['predictions'], 'changed shutters')
    files = [Path(__file__),Path(camera.__file__),study.PLAN,study.HOME/'summary.json',
             HOME/'fit.json',HOME/'geometry.json',HOME/'start.json']
    sources = {p.relative_to(ROOT).as_posix():sha(p) for p in files}
    meta = dict(pilot=root.name,fit=FIT,sources=sources,protocol=registration['protocol'])
    return meta,pilot.inventory(reg,'pilot'),read(root/'pilot/pred/lock.json')['files']


def locks(base):
    pins = {}
    for name,dest in PILOTS.items():
        folder = base/dest
        lock = read(folder/'lock.json')
        reg,groups,_ = setup(base/name)
        require(sha(folder/'start.json')==lock['start'] and read(folder/'start.json')==reg
                and list(lock['files'])==list(groups)
                and all(sha(folder/(k+'.json'))==v for k,v in lock['files'].items()), 'changed replay')
        pins[name] = sha(folder/'lock.json')
    return pins


def run(action,base,pin):
    joint = base/fit.ID/'pilots.json'
    with patch.object(previous,'setup',setup), patch.object(previous.optics,'channel',camera.channel):
        if action=='predict':
            require(not joint.exists() and all(not (base/d).exists() for d in PILOTS.values()),
                    'existing replay')
            for name in PILOTS:
                setup(base/name)
            for name,dest in PILOTS.items():
                previous.predict(base/name,base/dest)
            write(joint,locks(base))
            print('joint',sha(joint))
        else:
            require(sha(joint)==pin and read(joint)==locks(base), 'missing joint lock')
            for name,dest in PILOTS.items():
                previous.score(base/name,base/dest,read(joint)[name])


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    run(args.action,args.base,args.pin)
