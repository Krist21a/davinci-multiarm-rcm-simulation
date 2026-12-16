"""Independent sequential optical replay of a native fixed-pitch WORK window."""
from contextlib import contextmanager
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import sys
from unittest.mock import patch

if __name__ == '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

from phase4_work_window import Window,SHAPE,work,split,require


@contextmanager
def reader(role,constants):
    require(role in ('edge','blade'))
    block = SharedMemory(create=True,size=8*SHAPE[0]*SHAPE[1])
    try:
        with (patch.object(work,'SHAPE',SHAPE),patch.object(split,'__file__',__file__),
              split.process(block,work.calibration(list(constants)),role) as device):
            yield device
    finally:
        block.close()
        block.unlink()


def worker(role):
    require(role in ('edge','blade'))
    if role == 'edge':
        geometry = split.direction.surface.calibration()
        def measure(arrays,constants):
            return split.direction.direction(tuple(Window(a) for a in arrays),geometry)
    else:
        fixed = split.bent.calibration()
        def measure(arrays,constants):
            return split.bent.observe(tuple(Window(a) for a in arrays),constants,fixed)
    with (patch.object(split.bent.arc.sensor,'boundary',split.bent.arc.arc.boundary),
          patch.object(split.bent,'section',split.lip.section),
          patch.multiple(work,SHAPE=SHAPE,observe=measure)):
        work.worker()


if __name__ == '__main__':
    worker(sys.argv[1])
