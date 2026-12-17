"""The fourth approach changes only the commanded path. Keep all optical readers locked."""
from pathlib import Path
from unittest.mock import patch

import phase4_chain_visible_replay as base
from phase4_chain_visible_replay import prior,sha
import phase4_terminal_budget as budget


def setup(exp,pin):
    return dict(base.setup(exp,pin),planner=sha(Path(budget.__file__)),budget_replay=sha(Path(__file__)))


def predict(exp,pin):
    with patch.multiple(prior,setup=setup,subsequent=base.subsequent):
        prior.predict(exp,pin)


def verify(exp,pin):
    with patch.object(prior,'setup',setup):
        return prior.verify(exp,pin)
