"""Re-read every stationary frame, including the final pair of passive observations."""
from pathlib import Path
from unittest.mock import patch

import phase4_chain_budget_replay as base
from phase4_chain_budget_replay import prior,sha
import phase4_distal_series as series
import phase4_terminal_hold as live


def setup(exp,pin):
    return dict(base.setup(exp,pin),distal_replay=sha(Path(__file__)),series=sha(Path(series.__file__)),
                frontier=sha(live.WORKER),passive=sha(Path(live.__file__)))


def subsequent(folder,files,ask,eye):
    # The first two cuts use Initial.measure, which is independent of supplement.read.
    # The third and fourth strokes have exactly eight WORK observations each.
    count = 0
    def measure(*args):
        nonlocal count
        count += 1
        live.check(count<=16,'too many late frames')
        return (live.MEASURE if count<=14 else live.observe(20+count))(*args)
    with patch.object(live.current.supplement,'read',measure):
        records = base.base.subsequent(folder,files,ask,eye)
    live.check(count==sum(len(r['hold']) for r in records.values()),'wrong passive frame count')
    return records


def predict(exp,pin):
    # Retain the earlier worker identity while verifying its sealed registration. Only
    # the new optical pipe should bind the distal worker when opening a session.
    channel = live.distal.approach.channel
    previous = channel.channel
    def open_wide():
        with patch.object(channel.candidate,'WORKER',live.WORKER):
            return previous()
    with (patch.object(channel,'channel',open_wide),
          patch.multiple(prior,setup=setup,subsequent=subsequent,pixels=series.pixels)):
        prior.predict(exp,pin)


def verify(exp,pin):
    with patch.object(prior,'setup',setup):
        return prior.verify(exp,pin)
