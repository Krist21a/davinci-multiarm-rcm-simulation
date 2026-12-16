"""Use the original single-shutter WORK reader on real central-window rays only."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_stationary_once as once
import phase4_work_window as window

work = once.work


class Rays(window.Window):
    @property
    def flags(self):
        return self.data.flags


def measure(reader,inputs,constants):
    return once.observe(reader,tuple(Rays(a) for a in inputs),constants)


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as camera:
        yield camera


if __name__=='__main__':
    with once.original.install():
        reader = work.observe
        with patch.multiple(work,SHAPE=window.SHAPE,observe=lambda a,c:measure(reader,a,c)):
            work.worker()
