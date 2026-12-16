"""Transfer of the metal-aware reconstruction. Score the identical four known exposures."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import phase4_open_surface_entry_replay as base
from phase4_open_surface_entry_replay import HOME,DATA,ROOT,sha,read,check
import phase4_open_visible_entry as eye

ID = 'phase4_open_visible_entry_v1'
OUT,PRIOR = DATA/ID,HOME/base.ID
PIN = 'aec3a9bf126598629f4d36917e6eb45dd6fed625644946d687d6a43fce5ed3b1'


def plan():
    protocol = original()
    report = read(PRIOR/'summary.json')
    check(sha(PRIOR/'summary.json')==PIN and read(PRIOR/'start.json')==protocol
          and report['lock']==sha(PRIOR/'lock.json') and report['scores']==sha(PRIOR/'scores.json')
          and read(PRIOR/'lock.json')['predictions']==sha(base.DATA/base.ID/'predictions.json')
          and not report['passed'] and report['unchanged']==4 and report['verified']==0,
          'unverified prior rejection')
    files = [Path(__file__),Path(eye.__file__)]
    for key in ('summary','scores','lock','start'):
        f = PRIOR/(key+'.json')
        check(sha(f)==sha(DATA/base.ID/f.name),'changed parent')
        files.append(f)
    protocol['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    protocol.update(id=ID,prior=PIN,change='Exploratory variant after all four strips were obscured. '
        'A single left metal channel 10..32 columns across must explain the missing strip. Require '
        'visible centre plus independent left, centre and right depth checks. Refit the current '
        'surface over +/-2 mm with every ray classified, 200..600 metal rays and >=800 real skin samples '
        'including >=250 on either side and >=90% valid unmasked. Retain all prior accuracy, movement, '
        'time and projection checks. This is not a new independent validation.')
    return protocol


original = base.plan


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--score')
    args = parser.parse_args()
    protocol = plan()
    with patch.multiple(base,plan=plan,eye=eye,OUT=OUT):
        if args.score:
            base.score(protocol,args.score)
        else:
            base.predict(protocol)
