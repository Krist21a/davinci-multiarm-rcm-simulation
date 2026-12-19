"""Second archived screen. Keep the full v1 negative set, measurement and veto requirements."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_complementary_screen as first
from phase4_complementary_screen import (DATA,HOME,ROOT,read,sha,check,lock,summarize)
import phase4_common_row_hold as optical

ID = 'phase4_complementary_screen_v2'
OUT = DATA/ID
PIN = '4d7e29a36c64103abbd243d3f0cdf550e7f5b69609345a07872d09f3f88eeb10'
BASE,ORIGINAL,PROTOCOL = first.OUT,first.ID,first.plan


def plan():
    with patch.multiple(first,ID=ORIGINAL,optical=optical.first):
        cfg = PROTOCOL()
    check(sha(BASE/'summary.json')==PIN==sha(HOME/ORIGINAL/'summary.json') and
          read(BASE/'start.json')==cfg and read(BASE/'lock.json')==lock(BASE) and
          read(BASE/'summary.json')['lock']==sha(BASE/'lock.json') and
          read(BASE/'summary.json')['scores']==sha(BASE/'scores.json'),'unverified initial comparison')
    paths = (Path(__file__),Path(optical.__file__))
    return dict(cfg,id=ID,previous=PIN,
        inputs={**cfg['inputs'],**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}},
        design=cfg['design']+' Both masks must independently satisfy visibility. Only their '
        'total sheet pixel counts may differ. All image positions, depths, width measurements, '
        'row sets, support counts and surface populations must still agree exactly.')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict',action='store_true')
    mode.add_argument('--score')
    args = p.parse_args()
    with patch.multiple(first,ID=ID,OUT=OUT,plan=plan,optical=optical):
        first.predict() if args.predict else first.score(args.score)
