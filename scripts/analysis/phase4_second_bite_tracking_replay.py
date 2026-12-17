"""Repeat the complete optical stream including anchored missing-span comparisons."""
from pathlib import Path
from unittest.mock import patch

import phase4_second_bite_replay as previous
import phase4_second_bite_tracking as tracking
from phase4_second_bite_replay import base,sha

REPLAY = base.replay
SETUP = base.setup


def setup(exp,pin):
    return dict(SETUP(exp,pin),extension=sha(Path(__file__)),parent=sha(Path(previous.__file__)))


def one(folder,files,ask,eye):
    history = tracking.History()
    with patch.object(base.live,'measurement',history.measure):
        return REPLAY(folder,files,ask,eye)


def predict(exp,pin):
    extra = base.live.EXTENSION+tracking.prior.prior.TAGS+tracking.control.EXTRA
    with patch.multiple(base,setup=setup,replay=one),patch.multiple(base.live,ORDER=tracking.ORDER,EXTENSION=extra):
        base.predict(exp,pin)


def verify(exp,pin):
    with patch.object(base,'setup',setup):
        return base.verify(exp,pin)
