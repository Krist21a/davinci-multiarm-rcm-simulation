"""Use the same visible-rim reader as the original closed trial during calibration and replay."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import phase4_curved_surface_replay as prior
from phase4_curved_surface_replay import (ROOT, HOME, DATA, SLOTS, TRAINING, read, sha, check,
                                           summarize, replay, previous, local)
import phase4_visible_rim as rim

ID = 'phase4_current_surface_v3'
OUT = DATA/ID
INTERRUPTED = prior.ID
PROTOCOL = prior.registration
PIN = 'bc22da9b66e540182b4c82cdde50be443ccef4472fc5b033cc151e62714fa287'


def registration():
    before = HOME/INTERRUPTED/'start.json'
    with patch.object(prior,'ID',INTERRUPTED):
        plan = PROTOCOL()
    check(sha(before)==PIN and read(before)==plan,'different interrupted calibration')
    plan['sources'].update({p.relative_to(ROOT).as_posix():sha(p)
                            for p in (Path(__file__),Path(rim.__file__),before)})
    return dict(plan,id=ID,interrupted=PIN,design=plan['design']+
        ' The previous calibration stopped before saving a fit or evaluating any prediction. '
        'Use the original visible-rim camera reader in both phases, including when one outer '
        'strip is occluded. Keep the same eight images, single global bias and all stress tests.')


@contextmanager
def study():
    with (patch.object(rim.sensor,'estimate',rim.estimate),
          patch.multiple(prior,ID=ID,OUT=OUT,registration=registration)):
        yield


if __name__=='__main__':
    with study():
        if sys.argv[1:]==['--predict']:
            prior.predict()
        else:
            check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
            prior.score(sys.argv[2])
