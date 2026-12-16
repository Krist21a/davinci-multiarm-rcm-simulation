"""Fixed-pitch central WORK window. No resizing, extrapolated rays, or padding."""
from contextlib import ExitStack,contextmanager
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import phase4_work_overlap as overlap
from phase4_work_overlap import packet,split,work,require

FULL = (1440,1920)
SHAPE = (1088,1152)
ORIGIN = tuple((a-b)//2 for a,b in zip(FULL,SHAPE,strict=True))
REGION = tuple(slice(o,o+n) for o,n in zip(ORIGIN,SHAPE,strict=True))
FOCAL = FULL[1]/(2*math.tan(math.radians(18)))
ANGLE = 2*math.atan(max(SHAPE)/(2*FOCAL))
VIEW = (SHAPE[1],SHAPE[0],math.degrees(ANGLE))


def offset(index,start,length):
    """Prohibit Python wraparound, silent truncation and incomplete measurement windows."""
    if isinstance(index,slice):
        if index.step not in (1,None) or index.start is None or index.stop is None or not (
                start <= index.start < index.stop <= start+length):
            raise IndexError('requested window extends outside measured rays')
        return slice(index.start-start,index.stop-start)
    v = np.asarray(index)
    if v.dtype.kind not in 'iu' or not v.size or v.min() < start or v.max() >= start+length:
        raise IndexError('requested ray outside measured window')
    return v.astype(np.intp,copy=False)-start


class Window:
    """Expose the calibrated pixel coordinate system, with data only for actual measured rays."""
    def __init__(self,data):
        require(data.shape[:2] == SHAPE and not data.flags.writeable)
        self.data = data
        self.shape,self.dtype = (*FULL,*data.shape[2:]),data.dtype

    def __getitem__(self,key):
        y,x = key
        return self.data[offset(y,ORIGIN[0],SHAPE[0]),offset(x,ORIGIN[1],SHAPE[1])]


class Checked(overlap.Checked):
    def read(self,inputs):
        original = work.observe
        def observe(arrays,constants):
            return original(tuple(Window(a) for a in arrays),constants)
        # The sealed observer hashes the compact input, independently on each reader.
        with patch.object(work,'observe',observe):
            return super().read(inputs)


def crop(arrays):
    require(all(a.shape[:2] == FULL for a in arrays))
    out = tuple(np.ascontiguousarray(a[REGION]) for a in arrays)
    for a in out:
        a.flags.writeable = False
    return out


@contextmanager
def channel(offsets,fit):
    with ExitStack() as stack:
        with patch.object(split,'__file__',__file__),patch.object(work,'SHAPE',SHAPE):
            camera = stack.enter_context(split.channel(offsets,fit))
        yield camera


def dispatch(camera,inputs,orient):
    # Keep all original packet validity checks and the independent worker timeouts.
    with patch.dict(packet.VIEWS,work=VIEW):
        return overlap.dispatch(camera,inputs,orient)


if __name__ == '__main__':
    with patch.object(overlap,'Checked',Checked),patch.object(work,'SHAPE',SHAPE):
        overlap.worker(sys.argv[1])
