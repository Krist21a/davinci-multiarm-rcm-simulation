"""Add a camera-local wall heading to the third closed placement only."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import phase4_surface_channel as previous
import phase4_observed_wall as wall
from phase4_surface_channel import window,work


def observe(arrays,constants):
    item = previous.observe(arrays,constants)
    chart,mark = item.get('chart'),item.get('landmark')
    if not (chart and chart.get('state')=='near' and mark and mark['prefix']==5
            and item.get('jaw')=='closed'):
        return item
    try:
        reading = wall.measure(arrays,constants)
    except (ValueError,IndexError,ArithmeticError,np.linalg.LinAlgError):
        reading = None
    return dict(item,direction_wall=reading)


@contextmanager
def channel(offsets,fit):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(offsets,fit) as camera:
        yield camera


if __name__=='__main__':
    with patch.multiple(work,SHAPE=window.SHAPE,observe=observe):
        work.worker()
