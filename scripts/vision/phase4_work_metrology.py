"""A single restricted WORK process for both jaw states. No command or endpoint model."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_open_convergence_channel as opened

work = opened.work
sequence = opened.previous.sequence
geometry = opened.previous.sensor


def observe(inputs,constants,fixed):
    calibration,bias = fixed
    base = sequence.observe(inputs,constants,calibration)
    if base['mode']=='open':
        measurement = geometry.observe(inputs,base['distance'],calibration,bias)
        return dict(base,material=measurement)
    work.check(base['jaw']=='closed' and base['mode'] in ('tracking','measured'))
    return base


@contextmanager
def channel(offsets,fit):
    with patch.object(work,'__file__',__file__),work.channel(offsets,fit) as reader:
        yield reader


if __name__=='__main__':
    fixed = opened.calibration()
    with patch.object(geometry,'surface',opened.sensor.surface),patch.object(
            work,'observe',lambda inputs,constants:observe(inputs,constants,fixed)):
        work.worker()
