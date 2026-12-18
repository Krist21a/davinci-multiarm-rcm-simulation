"""Add a material surface measurement only in the observed three-row near view."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import phase4_second_surface as sensor
from phase4_continuation_view import work,window

ORIGINAL = work.observe


def observe(arrays,constants):
    item = ORIGINAL(tuple(window.Window(a) for a in arrays),constants)
    chart,mark = item['chart'],item['landmark']
    if not (chart and mark and chart['state']=='near' and mark['prefix']==3):
        return item
    try:
        extra = sensor.observe(arrays,constants)
    except (ValueError,IndexError,ArithmeticError,np.linalg.LinAlgError):
        extra = None
    return dict(item,second_surface=extra)


@contextmanager
def channel(offsets,fit):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(offsets,fit) as worker:
        yield worker


if __name__=='__main__':
    with patch.multiple(work,SHAPE=window.SHAPE,observe=observe):
        work.worker()
