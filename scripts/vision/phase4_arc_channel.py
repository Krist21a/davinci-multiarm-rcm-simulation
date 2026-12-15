"""Inject the closed reader only at the aperture dispatcher, leaving its prior intact."""
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

from phase4_arc_metrology import both, closed, work


@contextmanager
def channel(offsets,fit):
    with patch.object(work,'__file__',__file__),work.channel(offsets,fit) as reader:
        yield reader


@contextmanager
def install():
    fixed = both.opened.calibration()
    distal = closed.sensor.original.tool
    tool = partial(closed.sensor.tool,coefficients=closed.calibration())
    work.check(both.sequence.closed is closed.sensor.original and closed.work is work)
    with patch.object(closed.sensor,'boundary',closed.arc.boundary), \
            patch.object(both.sequence,'closed',SimpleNamespace(tool=tool)), \
            patch.object(both.geometry,'surface',both.opened.sensor.surface), \
            patch.object(work,'observe',lambda inputs,constants:both.observe(inputs,constants,fixed)):
        work.check(closed.sensor.original.tool is distal)
        yield


if __name__=='__main__':
    with install():
        work.worker()
