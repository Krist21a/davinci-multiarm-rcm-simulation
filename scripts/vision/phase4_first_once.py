"""Reuse identical calculations inside one immutable optical exposure only."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack,contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_first_observer as original
import phase4_stage_observer as stage
import phase4_stationary_once as once
from phase4_first_observer import work,window,near,require,landmark

DATUM = (*once.DATUM,stage,near.previous,stage.contour.original)


def measure(inputs,constants,geometry):
    require(len(inputs)==3 and all(not a.flags.writeable for a in inputs))
    views = tuple(window.Window(a) for a in inputs)

    def current(a):
        for view in views:
            if view.data is a:
                return view
        raise ValueError('unrelated image')

    sensor = landmark.sensor
    reference = sensor.reference_frame
    frame = None

    def rim(arrays,ref,geom,b):
        nonlocal frame
        require(all(x is y for x,y in zip(arrays,views,strict=True)) and
                geom is geometry['rim'] and b is geometry['bearing'])
        if frame is None:
            frame = (ref,reference(arrays,ref,geom,b))
        require(ref is frame[0])
        return frame[1]

    # Each function sees exactly the same array objects and the same fourth argument.
    # Nothing is indexed by address or kept when this call returns or refuses.
    with ExitStack() as scope:
        def share(modules,name,immutable=False):
            fn = getattr(modules[0],name)
            require(all(getattr(m,name) is fn for m in modules))
            compute = once.local(views,fn,immutable=immutable)
            for m in modules:
                scope.enter_context(patch.object(m,name,compute))
        scope.enter_context(patch.object(window,'Window',current))
        scope.enter_context(patch.object(sensor,'reference_frame',rim))
        share(DATUM,'datum',True)
        share((once.detector,),'estimate')
        share((once.chart,stage.contour.original),'far_axis')
        return original.measure(inputs,constants,geometry)


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as camera:
        yield camera


if __name__=='__main__':
    fixed = landmark.surface.calibration()
    with ThreadPoolExecutor(1) as pool:
        pool.submit(lambda: None).result()
        with patch.multiple(work,SHAPE=window.SHAPE,observe=lambda a,c:measure(a,c,fixed),
                            Observer=lambda constants:window.overlap.Checked(constants,pool)):
            work.worker()
