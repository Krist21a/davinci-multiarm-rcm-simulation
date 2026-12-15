"""One restricted WORK observer for closed and open unprinted images. No actions."""
from contextlib import contextmanager
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_closed_arc_channel as closed
import phase4_work_metrology as both

work = both.work


@contextmanager
def channel(offsets,fit):
    with patch.object(work,'__file__',__file__),work.channel(offsets,fit) as reader:
        yield reader


if __name__=='__main__':
    fixed = both.opened.calibration()
    tool = partial(closed.sensor.tool,coefficients=closed.calibration())
    work.check(both.sequence.closed is closed.sensor.original and closed.work is work)
    with patch.object(closed.sensor,'boundary',closed.arc.boundary), \
            patch.object(both.sequence.closed,'tool',tool), \
            patch.object(both.geometry,'surface',both.opened.sensor.surface), \
            patch.object(work,'observe',lambda inputs,constants:both.observe(inputs,constants,fixed)):
        work.worker()
