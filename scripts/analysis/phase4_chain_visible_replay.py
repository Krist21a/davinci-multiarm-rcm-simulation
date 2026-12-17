"""Repeat the late WORK reads with the same independent visible-rim channel as the live controller."""
from pathlib import Path
from unittest.mock import patch

import phase4_chain_consensus_replay as base
from phase4_chain_consensus_replay import prior,sha
import phase4_chain_visible as current


def setup(exp,pin):
    return dict(base.setup(exp,pin),visible=sha(Path(__file__)),rim=sha(Path(current.rim.__file__)))


def subsequent(folder,files,ask,eye):
    if not prior.read(folder/'run.json')['cycles']:
        return {}
    with current.rim.channel(*current.session.first.archive.constants()) as late_eye:
        return base.subsequent(folder,files,ask,late_eye)


def predict(exp,pin):
    with patch.multiple(prior,setup=setup,subsequent=subsequent):
        prior.predict(exp,pin)


def verify(exp,pin):
    with patch.object(prior,'setup',setup):
        return prior.verify(exp,pin)
