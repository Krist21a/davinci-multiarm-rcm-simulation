"""Remeasure all WORK, HOLD and paired REVIEW images before inspecting second-bite mechanics."""
from pathlib import Path
from unittest.mock import patch

import phase4_second_replay as base
import phase4_second_bite_session as session
from phase4_second_replay import sha

SETUP = base.setup


def setup(exp,pin):
    return dict(SETUP(exp,pin),extension=sha(Path(__file__)))


def predict(exp,pin):
    extra = base.live.EXTENSION+session.prior.TAGS+session.control.EXTRA
    with patch.object(base,'setup',setup),patch.multiple(base.live,ORDER=session.ORDER,EXTENSION=extra):
        base.predict(exp,pin)


def verify(exp,pin):
    with patch.object(base,'setup',setup):
        return base.verify(exp,pin)
