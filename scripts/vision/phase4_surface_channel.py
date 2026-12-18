"""Camera-local late WORK channel. Same measured rays for metal, wall and fitted material."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import phase4_visible_rim as rim
import phase4_curved_surface as surface
from phase4_visible_rim import window,work

MATERIAL_MM = 0.04483092624104366
METAL_MM = 0.0629075498111898


def observe(arrays,constants):
    original = rim.observe(arrays,constants)
    chart = original.get('chart')
    mark = original.get('landmark')
    if not (chart and mark and chart.get('state')=='near' and mark['prefix']==7):
        return original
    try:
        with patch.object(rim.sensor,'estimate',rim.estimate):
            data = surface.observe(arrays,constants,MATERIAL_MM)
    except (ValueError,IndexError,ArithmeticError,np.linalg.LinAlgError):
        data = None
    # A missing extra measurement is not a substitute for the current wall observation.
    # Only the two final positioning exposures will consume this field.
    return dict(original,surface=data)


@contextmanager
def channel(offsets,fit):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(offsets,fit) as camera:
        yield camera


if __name__=='__main__':
    with patch.multiple(work,SHAPE=window.SHAPE,observe=observe):
        work.worker()
