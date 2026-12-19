"""Same optical cohort, full movement at both columns, symmetric reprojection errors."""
from pathlib import Path
import sys
from unittest.mock import patch

import phase4_open_contour_screen as original
from phase4_open_contour_screen import (DATA,HOME,ROOT,read,sha,check,lock)
import phase4_symmetric_contour as eye

ID = 'phase4_symmetric_contour_v1'
OUT = DATA/ID
PIN = 'a8fa7b59c279c11b231568a2201561ec5ad5ad00d8a565573d899081dd540974'
BASE,PROTOCOL = original.OUT,original.plan


def plan():
    with patch.multiple(original,ID=BASE.name,eye=eye.prior):
        cfg = PROTOCOL()
    check(sha(BASE/'summary.json')==PIN==sha(HOME/BASE.name/'summary.json')
          and read(BASE/'start.json')==cfg and read(BASE/'lock.json')==lock(BASE)
          and read(BASE/'summary.json')['scores']==sha(BASE/'scores.json'),'unverified original')
    paths = (Path(__file__),Path(eye.__file__))
    return dict(cfg,id=ID,previous=PIN,
        inputs={**cfg['inputs'],**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}},
        design=cfg['design']+' Transport both columns, independently, by native scene '
        'contours. Split the optical reprojection residual equally, retaining the full inferred '
        'motion. Refit native depth separately for both corrected pixels. Never fill a missing '
        'point or reuse depth. Retain both spatial scales, the independent loaded comparison '
        'and all five optical references. No choice among rows or comparisons.')


def summarize(rows):
    with patch.object(original,'eye',eye):
        return original.summarize(rows)


if __name__=='__main__':
    with patch.multiple(original,ID=ID,OUT=OUT,eye=eye,plan=plan):
        cfg = plan()
        if sys.argv[1:]==['--predict']:
            original.predict(cfg)
        else:
            check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
            original.score(sys.argv[2],cfg)
