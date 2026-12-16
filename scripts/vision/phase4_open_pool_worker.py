"""Development WORK reader with a pooled refinement only at a visible stationary opening."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_open_arrival as prior
from phase4_open_arrival import station,window,work,check

PROFILE = Path(__file__).resolve().parents[2]/'validation/task/phase4_open_joint_v1/calibration/profile.json'
PIN = '0b437abd42b31a7d5be1d82c1fc8b299b6300a44595bf39b952c741a2603853e'


def calibration():
    with patch.multiple(station,PROFILE=PROFILE,PIN=PIN):
        return station.calibration()


def distant(row):
    return (row.get('observed') and row['profiles']['station']['valid']
            and np.linalg.norm(np.subtract(row['edge_m'],row['tip_m']))>.010)


def measure(inputs,constants,geometry,original,pooled):
    locate = station.measure
    def refine(*args):
        old = locate(*args)
        if not distant(old):
            return old
        new = locate(inputs,constants,geometry,pooled)
        check(distant(new) and all(old[k]==new[k] for k in ('rough_m','edge_m','jaw','samples','width')))
        return new
    with patch.object(station,'measure',refine):
        return prior.measure(inputs,constants,geometry,original)


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as reader:
        yield reader


if __name__=='__main__':
    fixed = station.base.model.calibration()
    original,pooled = station.calibration(),calibration()
    with patch.multiple(work,SHAPE=window.SHAPE,observe=lambda images,c:measure(images,c,fixed,original,pooled)):
        work.worker()
