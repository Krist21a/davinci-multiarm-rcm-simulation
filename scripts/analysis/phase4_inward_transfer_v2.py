"""Restore the original WORK dimensions when decoding archived exposures."""
from pathlib import Path
import sys
from unittest.mock import patch

import phase4_inward_transfer as old
from phase4_inward_transfer import DATA,ROOT,live,read,sha,check,PIN
from phase4_reacquire_audit import replay

ID = 'phase4_inward_transfer_v2'
OUT = DATA/ID
FIRST = old.OUT
BASE = old.plan


def plan(pin):
    with patch.multiple(old,ID=FIRST.name,OUT=FIRST):
        cfg = BASE(pin)
    check(cfg==read(FIRST/'start.json') and not (FIRST/'lock.json').exists() and
          not (FIRST/'predictions.json').exists(),'different failed registration')
    files = [Path(__file__),Path(replay.old.host.packet.__file__),Path(replay.old.window.__file__)]
    cfg['inputs'].update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(cfg,id=ID,previous=sha(FIRST/'start.json'),
                amendment='V1 failed before prediction. Restore the registered WORK window during '
                          'image decoding. Preserve every cohort, vote, comparison and optical digest.')


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'expected seal')
    with (patch.multiple(old,ID=ID,OUT=OUT,plan=plan),live.optics(),live.route.development(),
          patch.dict(replay.old.host.packet.VIEWS,work=replay.old.window.VIEW)):
        (old.predict if sys.argv[1]=='--predict' else old.score)(sys.argv[2])
