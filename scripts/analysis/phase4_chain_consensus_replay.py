"""Repeat the complete optical history with the registered post-second-return supplement."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import phase4_chain_replay as prior
import phase4_chain_consensus as current
from phase4_chain_replay import sha,tracked

ORIGINAL = prior.subsequent
SETUP = prior.setup


class Initial(tracked.History):
    def measure(self,ask,reference,arrays):
        # The supplementary path is not available in the initial two cuts.
        with patch.object(tracked.bridge,'read',current.supplement.ORIGINAL):
            return super().measure(ask,reference,arrays)


def subsequent(*args):
    with patch.object(tracked,'History',Initial),patch.object(tracked.bridge,'read',current.supplement.read):
        return ORIGINAL(*args)


def setup(exp,pin):
    return dict(SETUP(exp,pin),consensus=sha(Path(__file__)),controller=sha(Path(current.__file__)),
                supplement=sha(Path(current.supplement.__file__)))


@contextmanager
def protocol():
    with patch.multiple(prior,setup=setup,subsequent=subsequent):
        yield


def predict(exp,pin):
    with protocol():
        prior.predict(exp,pin)


def verify(exp,pin):
    with protocol():
        return prior.verify(exp,pin)
