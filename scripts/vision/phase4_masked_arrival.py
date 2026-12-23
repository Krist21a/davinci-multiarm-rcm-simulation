"""Single-pass WORK reader for a dedicated paired simulation. No knowledge of task time or pose."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_open_pool_worker as pool
from phase4_entry_occlusion import identify,original_fit,eye,window,work,station


def front_fit(rgb,z,valid,ref):
    hidden = [v['column'] for v in identify(rgb,z,valid,ref)]
    original = eye.centre
    def centre(u,edge,width,skin,occluded):
        return original(u,edge,np.where(np.isin(u,hidden),0,width),skin,occluded)
    with patch.object(eye,'centre',centre):
        return original_fit(rgb,z,valid,ref)


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as reader:
        yield reader


if __name__=='__main__':
    fixed = station.base.model.calibration()
    original,pooled = station.calibration(),pool.calibration()
    def observe(images,c):
        with patch.object(eye,'front_fit',front_fit):
            return pool.measure(images,c,fixed,original,pooled)
    with patch.multiple(work,SHAPE=window.SHAPE,observe=observe):
        work.worker()
