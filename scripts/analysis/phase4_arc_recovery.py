"""Recover an interrupted WORK dispatcher before any prediction file was sealed."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_arc_transfer as trial
from phase4_arc_transfer import ROOT, HOME, read, sha, require, baseline
import phase4_arc_channel as camera

RECORD = HOME/'recovery.json'
ORIGINAL = trial.inventory


def inventory(base):
    record = read(RECORD)
    start = ORIGINAL(base)
    parent = base/trial.ID
    require(record['id']==trial.ID and sha(parent/'start.json')==record['interrupted']
            and read(parent/'start.json')==start
            and {f.name for f in parent.iterdir()}<={'start.json','replay'},'changed interrupted run')
    files = [RECORD,Path(__file__),Path(camera.__file__)]
    return dict(previous=start,groups=start['groups'],recovery=record,
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def run(action,base,out,pin=None):
    require(out.resolve()==(base/trial.ID/'replay').resolve(),'unexpected target')
    with patch.object(trial,'inventory',inventory),patch.object(trial.camera,'channel',camera.channel):
        return trial.run(action,base,out,pin)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('predict','score'))
    for key in ('base','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--pin')
    args = parser.parse_args()
    run(args.action,args.base,args.out,args.pin)
