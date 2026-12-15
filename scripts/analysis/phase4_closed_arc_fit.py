"""Recalibrate the same contour using columns supported by a visible cross-section."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_closed_cap_fit as previous
from phase4_closed_cap_fit import ROOT, read, sha, require
import phase4_closed_cap_replay as rejected
import phase4_closed_arc as sensor

ID = 'phase4_closed_arc_v1'
HOME = ROOT/'validation/task'/ID
SPEC = ROOT/'config/learn'/(ID+'.json')
FAILED = previous.HOME/'replay'
ORIGINAL = previous.registration
SOURCES = rejected.sources


def registration():
    plan = read(SPEC)
    base = ORIGINAL()
    result = read(FAILED/'summary.json')
    # The historical source audit reads its own calibration registration.
    with patch.object(previous,'registration',ORIGINAL):
        pins = SOURCES()
    require(plan['id']==ID and plan['parent']==previous.ID and plan['failure']==sha(FAILED/'summary.json')
            and not result['passed'] and result['digests']==219 and sha(FAILED/'lock.json')==result['lock']
            and sha(FAILED/'scores.json')==result['scores']
            and sha(FAILED/'start.json')==read(FAILED/'lock.json')['start']
            and read(FAILED/'start.json')['sources']==pins,'changed failed transfer')
    files = [Path(__file__),Path(sensor.__file__),Path(previous.__file__),SPEC,
             *[FAILED/(k+'.json') for k in ('start','lock','scores','summary')]]
    return dict(protocol=plan,previous=base,inputs=base['inputs'],frames=base['frames'],
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in files})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    with patch.object(previous,'registration',registration),patch.object(sensor.cap,'boundary',sensor.boundary):
        previous.calibrate(args.root,args.out)
