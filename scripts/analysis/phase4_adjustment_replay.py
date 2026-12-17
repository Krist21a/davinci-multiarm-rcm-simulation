"""Repeat optical measurements through serial 16 before reviewing any support positions."""
from pathlib import Path
from unittest.mock import patch

import phase4_second_replay as base
import phase4_adjustment_session as live
from phase4_second_replay import read,sha

SETUP = base.setup


def setup(exp,pin):
    return dict(SETUP(exp,pin),extension=sha(Path(__file__)))


def predict(exp,pin):
    with patch.object(base,'setup',setup),patch.multiple(base.live,ORDER=live.ORDER,EXTENSION=base.live.EXTENSION+live.TAGS):
        base.predict(exp,pin)


def verify(exp,pin):
    with patch.object(base,'setup',setup):
        return base.verify(exp,pin)
