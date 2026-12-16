"""Share one fixed-edge fit within one narrow exposure. Never cache across shared-page writes."""
from contextlib import contextmanager
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_narrow_window as window
from phase4_narrow_window import (SHAPE,FULL,ORIGIN,bind,translated,bridge,optics,projected,require,Unreadable)


def fitting(inputs):
    result = None

    def once(rgb,depth,valid,angle):
        nonlocal result
        require(angle==20 and all(isinstance(ray,window.Rays) and ray.data is original
                and not original.flags.writeable for ray,original in zip((rgb,depth,valid),inputs,strict=True)))
        if result is None:
            result = optics.wall.datum(rgb,depth,valid,angle)
        return result
    return once


def pipeline(inputs):
    # Both original entry points fit exactly the same edge on exactly the same three sensor planes.
    require(projected.pixels.datum is optics.wall.datum)
    datum = fitting(inputs)
    profile = bind(optics.wall.profile,datum=datum)
    wall = bind(optics.wall.read,profile=profile)
    original = projected.pixels
    pixels = SimpleNamespace(regions=bind(original.regions,datum=datum),
                             measure=original.measure,progress=original.progress)
    observe = bind(projected.observe,pixels=pixels)
    return bind(optics.Observer.observe,SHAPE=SHAPE,
                wall=SimpleNamespace(require=require,Unreadable=Unreadable,read=translated(wall)),
                chord=SimpleNamespace(observe=translated(observe)),contour=translated(optics.contour))


class Observer(optics.Observer):
    def observe(self,inputs):
        # The bridge reuses the same array identities for every request. Keep the fit on this stack.
        return pipeline(inputs)(self,inputs)


worker = bind(bridge.worker,images=window.images,optics=SimpleNamespace(Observer=Observer))


@contextmanager
def channel(models=None,selection=None):
    require(optics.SHAPE==FULL and tuple(2*s+n for s,n in zip(ORIGIN,SHAPE,strict=True))==FULL)
    with patch.multiple(bridge,__file__=__file__,images=window.images,BYTES=8*math.prod(SHAPE)):
        with bridge.channel(models,selection) as reader:
            yield reader


if __name__=='__main__':
    worker()
