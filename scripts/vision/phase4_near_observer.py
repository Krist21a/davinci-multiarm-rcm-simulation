"""Use the same camera-local, distance-specific tip calibration at either closed stop."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

from phase4_stage_observer import window,contour,datum,visible_span,work,coordinates,require


def measure(inputs,constants):
    arrays = tuple(window.Window(a) for a in inputs)
    with patch.object(contour.original,'exposed_wall',contour.exposed_wall):
        result = contour.original.measure(arrays,constants)
    if not result['observed']:
        return result
    axis = datum(*arrays,36)
    borders = visible_span(*arrays,axis)
    tip = contour.tip.estimate(*arrays,constants[0])
    point = state = None
    if tip.get('jaw')=='closed' and 'tip_m' in tip:
        state,basis = coordinates(dict(result,tip_m=tip['tip_m']))
        if state in ('near','remote'):
            bias = np.asarray(constants[1][state]['tip_mm'])
            require(bias.shape==(3,) and np.linalg.norm(bias)<=.15)
            point = (np.array(tip['tip_m'])+.001*basis@bias).tolist()
    return dict(result,borders=borders,jaw=tip.get('jaw'),tip_m=point,state=state)


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as camera:
        yield camera


if __name__=='__main__':
    with patch.multiple(work,SHAPE=window.SHAPE,observe=measure):
        work.worker()
