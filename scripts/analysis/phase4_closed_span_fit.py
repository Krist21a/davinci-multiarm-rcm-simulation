"""Test the unchanged depth fit with two more disjoint rows, preserving the failed fit."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_closed_depth_fit as previous
from phase4_closed_depth_fit import ROOT, read, write, sha, require, prior, archive, legacy, transfer
import phase4_closed_span as sensor

ID = 'phase4_closed_span_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/learn'/(ID+'.json')
ORIGINAL = previous.registration


def registration():
    start = ORIGINAL()
    plan = read(SPEC)
    failed = previous.HOME/'failure.json'
    record = read(failed)
    require(plan['id']==ID and plan['previous']==previous.ID and plan['failure']==sha(failed)
            and record['passed'] is False and record['coefficients'] is None
            and record['start']==sha(previous.HOME/'start.json') and read(previous.HOME/'start.json')==start
            and len(record['support'])==16 and record['support']['fit_0/aux/009_work']['complete']==9,
            'missing first fit failure')
    files = [SPEC,Path(__file__),Path(sensor.__file__),failed]
    return dict(previous=start,protocol=plan,inputs=start['inputs'],frames=start['frames'],
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    with patch.object(previous,'registration',registration),patch.object(sensor.depth,'strip',sensor.strip):
        previous.calibrate(args.root,args.out)
