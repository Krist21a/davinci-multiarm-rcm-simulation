"""Verify the calibrated raw wide window and each earlier measurement before reading physical truth."""
from pathlib import Path
from unittest.mock import patch

import phase4_chain_budget_replay as base
from phase4_chain_budget_replay import prior,sha
import phase4_bank_series as series
from phase4_bank_series import live


def setup(exp,pin):
    return dict(base.setup(exp,pin),bank_replay=sha(Path(__file__)),series=sha(Path(series.__file__)),
                frontier=sha(live.WORKER))


def predict(exp,pin):
    with (live.optical(),patch.multiple(prior,setup=setup,subsequent=base.base.subsequent,pixels=series.pixels)):
        prior.predict(exp,pin)


def verify(exp,pin):
    with patch.object(prior,'setup',setup):
        return prior.verify(exp,pin)
