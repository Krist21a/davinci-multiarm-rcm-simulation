"""Overlap the fixed-edge fit with packet verification on one immutable narrow exposure."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_narrow_datum as shared
from phase4_narrow_datum import SHAPE,FULL,ORIGIN,window,bind,bridge,optics,require


def fit(inputs):
    return optics.wall.datum(*(window.Rays(a) for a in inputs),20)


def evaluate(observer,inputs,pool):
    rgb,z,valid = inputs
    require(rgb.shape==(*SHAPE,3) and z.shape==valid.shape==SHAPE and rgb.dtype==np.uint8
            and z.dtype==np.float32 and valid.dtype==bool
            and all(a.flags.c_contiguous and not a.flags.writeable for a in inputs))
    pending = pool.submit(fit,inputs)
    try:
        def fitting(packet):
            require(packet is inputs)
            def resolve(a,b,c,angle):
                require(angle==20 and all(isinstance(r,window.Rays) and r.data is v and not v.flags.writeable
                                          for r,v in zip((a,b,c),packet,strict=True)))
                return pending.result()
            return resolve
        # The consumer hashes, validates and rejects stale frames before asking for the fit.
        # Only the immutable edge calculation crosses threads. All history stays on this thread.
        read = bind(shared.pipeline,fitting=fitting)(inputs)
        return read(observer,inputs)
    finally:
        # Even an early duplicate, invalid depth, or observer fault must release the input
        # before the single-writer bridge replies and the next frame can reuse the page.
        pending.exception()


def run():
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix='edge') as pool:
        pool.submit(bool,True).result()
        class Observer(optics.Observer):
            def observe(self,inputs):
                return evaluate(self,inputs,pool)
        worker = bind(bridge.worker,images=window.images,optics=SimpleNamespace(Observer=Observer))
        worker()


@contextmanager
def channel(models=None,selection=None):
    require(optics.SHAPE==FULL and tuple(2*s+n for s,n in zip(ORIGIN,SHAPE,strict=True))==FULL)
    with patch.multiple(bridge,__file__=__file__,images=window.images,BYTES=8*math.prod(SHAPE)):
        with bridge.channel(models,selection) as reader:
            yield reader


if __name__=='__main__':
    run()
