"""Run the original wall estimator on actual full-size WORK rays, in an isolated process."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_wall_channel as wall
from phase4_wall_channel import window,work


def native(a):
    work.check(a.shape[:2]==window.FULL and not a.flags.writeable)
    return a


@contextmanager
def channel(offsets,fit):
    # Keep the resident window worker and its buffer shape unchanged.
    from phase4_field_native import native as isolated
    module = isolated()
    with patch.object(module,'__file__',__file__),module.channel(offsets,fit) as reader:
        yield reader


if __name__=='__main__':
    work.check(work.SHAPE==window.FULL and wall.wall.window is window)
    with patch.object(window,'Window',native),patch.object(work,'observe',wall.observe):
        work.worker()
