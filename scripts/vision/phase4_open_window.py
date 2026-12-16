"""Check visible jaw width and remeasure the open tool from the current WORK image alone."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_work_window as window
import phase4_closed_surface_channel as model
import phase4_optical_tip as metal
import phase4_rim_profile as wall
from phase4_work_channel import check
import phase4_work_channel as work


def measure(inputs,constants,geometry):
    check(len(inputs)==3 and all(not a.flags.writeable for a in inputs))
    images = tuple(window.Window(a) for a in inputs)
    coarse = metal.estimate(*images,constants[0])
    state = coarse.get('jaw')
    check(state in ('open','closed') and coarse['samples']>=220)
    row = dict(jaw=state,width=coarse['width'],samples=coarse['samples'],
               rough_m=None,tip_m=None,edge_m=None,observed=False)
    if state!='open':
        return row
    check(10<=row['width']<=21)
    reading = wall.observe(*images,constants[0],geometry['rim'])
    if not reading['observed']:
        return dict(row,rough_m=coarse['tip_m'])
    check(reading['rough_m']==coarse['tip_m'])
    points = np.array([reading[k] for k in ('rough_m','tip_m','edge_m')],dtype=float)
    check(points.shape==(3,3) and np.isfinite(points).all()
          and np.all((points[:,2]>.10) & (points[:,2]<.17)))
    return dict(row,rough_m=reading['rough_m'],tip_m=reading['tip_m'],
                edge_m=reading['edge_m'],observed=True)


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as reader:
        yield reader


if __name__=='__main__':
    fixed = model.calibration()
    with patch.multiple(work,SHAPE=window.SHAPE,observe=lambda images,c:measure(images,c,fixed)):
        work.worker()
