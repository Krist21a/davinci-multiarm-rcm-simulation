"""One image in calibrated WORK coordinates. No episode, pose or REVIEW metadata in the worker."""
from contextlib import contextmanager
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import phase4_work_window as window
from phase4_work_window import work


@contextmanager
def channel(offsets,fit):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(offsets,fit) as camera:
        yield camera


def capture(camera,arrays):
    """One stationary result. The transport watchdog kills a hung process, never reuses a reply."""
    start = perf_counter_ns()
    work.check(not camera.fault and len(arrays)==3)
    camera.fault = True
    for src,dst in zip(arrays,camera.buffer,strict=True):
        work.check(type(src) is np.ndarray and src.shape==dst.shape and src.dtype==dst.dtype
                   and src.flags.c_contiguous and not src.flags.writeable)
        np.copyto(dst,src,casting='no')
    work.bridge.write(camera.proc.stdin,'capture')
    digest = work.bridge.optics.fingerprint(arrays)
    reply = camera.receive(15.)
    work.check(reply['digest']==digest and type(reply['bound']) is bool)
    camera.fault = not reply['bound']
    duration = (perf_counter_ns()-start)*1.e-6
    return dict(result=reply,ms=duration,timely_200_ms=duration<=200.)


if __name__=='__main__':
    observe = work.observe
    def calibrated(arrays,constants):
        return observe(tuple(window.Window(a) for a in arrays),constants)
    with patch.multiple(work,SHAPE=window.SHAPE,observe=calibrated):
        work.worker()
