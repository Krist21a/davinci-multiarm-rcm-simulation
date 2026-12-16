"""Keep source verification outside the optical module substitution. No change to the reader."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import phase4_open_visible_entry_replay as interrupted
from phase4_open_visible_entry_replay import base,eye,ROOT,HOME,DATA,read,check,sha

ID = 'phase4_open_visible_entry_v2'
OUT = DATA/ID
PRIOR = DATA/interrupted.ID
PIN = '478ffbf55b2de26629459b173e79033190da294428588b33fe6dd403d364dc87'
ORIGINAL = base.eye


def plan():
    with patch.object(base,'eye',ORIGINAL):
        protocol = interrupted.plan()
    check(sha(PRIOR/'start.json')==PIN and read(PRIOR/'start.json')==protocol
          and list(PRIOR.iterdir())==[PRIOR/'start.json'],'unexpected interrupted batch')
    protocol['sources'][Path(__file__).relative_to(ROOT).as_posix()] = sha(Path(__file__))
    protocol.update(id=ID,interruption=PIN,repair='First invocation stopped before any prediction seal. '
        'Recompute the old source list with its actual original optics during verification. '
        'Preserve all settings and include all four archived images. No online capture or new family.')
    return protocol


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
