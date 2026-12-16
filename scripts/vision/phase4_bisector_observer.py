"""Unprinted entry and calibrated far-edge measurements from the same physical exposure."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_near_observer as previous
from phase4_near_observer import work,window,require
import phase4_entry_direction as edge


def measure(inputs,constants,geometry):
    row = previous.measure(inputs,constants)
    if not row.get('observed'):
        return row
    arr = tuple(window.Window(a) for a in inputs)
    frame = edge.direction(arr,geometry)
    axes = np.asarray(frame['axes'])
    chord = np.array([row['u'],row['v']])
    require(axes.shape==(3,3) and np.allclose(axes@axes.T,np.eye(3),rtol=0.,atol=1.e-6)
            and np.linalg.det(axes)>0. and .15<frame['half_mm']<.45 and 0.<=frame['depth_check_mm']<=.25)
    cos = np.sum(axes[:2]*chord,axis=1)
    require(np.all(cos>=np.cos(np.deg2rad(2.))))
    # Keep the measured entry and tip. Only the axes come from the depth-checked fixed edge.
    return dict(row,u=axes[0].tolist(),v=axes[1].tolist(),chord=chord.tolist(),
                half_mm=frame['half_mm'],depth_check_mm=frame['depth_check_mm'])


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as camera:
        yield camera


if __name__=='__main__':
    geometry = edge.surface.calibration()
    with patch.multiple(work,SHAPE=window.SHAPE,observe=lambda a,c:measure(a,c,geometry)):
        work.worker()
