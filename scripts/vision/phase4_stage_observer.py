"""Only the measured, unprinted WORK crop enters this process. No simulation interface."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_entry_contour as contour
import phase4_work_window as window
from phase4_entry_surface import work,datum,face,require,lift
from phase4_work_chart_v3 import coordinates

LEVELS = (34,42,50,58,66,74)


def visible_span(rgb,depth,valid,axis):
    """Two visible borders of the central patch, including occlusions. Never infer hidden width."""
    du = np.arange(-270,271)
    levels = np.add.outer(LEVELS,np.arange(-3,4)).reshape(-1)
    u,d = np.meshgrid(du,levels)
    x,y = axis.pixels(u,d)
    pixels = face(rgb[y,x])
    require(pixels[:,270].all())
    values = []
    for sign in (-1,1):
        side = pixels[:,270::sign]
        require((~side).any(1).all())
        edge = (np.argmax(~side,axis=1)-1).reshape(len(LEVELS),7)
        mid = np.median(edge,axis=1).astype(int)
        require((mid>80).all() and (mid<265).all())
        # Sample inside the actual skin, away from both the border and metal.
        delta = sign*(mid[:,None,None]-np.arange(6,22))
        row = levels.reshape(len(mid),7,1)
        ix,iy = axis.pixels(delta,row)
        z = depth[iy,ix]
        skin = face(rgb[iy,ix].reshape(len(mid),-1,3)).reshape(z.shape)
        good = skin & valid[iy,ix] & np.isfinite(z)
        require((good.mean((1,2))>.85).all())
        points = []
        for j in range(len(mid)):
            samples = z[j][good[j]]
            require(.10<samples.mean()<.17 and samples.std()<.0015)
            points.append(lift(ix[j,3,7],iy[j,3,7],float(np.median(samples))))
        values.append(points)
    return values


def measure(inputs,constants):
    arrays = tuple(window.Window(a) for a in inputs)
    with patch.object(contour.original,'exposed_wall',contour.exposed_wall):
        result = contour.original.measure(arrays,constants)
    if not result['observed']:
        return result
    axis = datum(*arrays,36)
    borders = visible_span(*arrays,axis)
    tip = contour.tip.estimate(*arrays,constants[0])
    point = None
    if tip.get('jaw')=='closed' and 'tip_m' in tip:
        state,basis = coordinates(dict(result,tip_m=tip['tip_m']))
        if state=='remote':
            bias = np.asarray(constants[1][state]['tip_mm'])
            require(bias.shape==(3,) and np.linalg.norm(bias)<=.15)
            point = (np.array(tip['tip_m'])+.001*basis@bias).tolist()
    return dict(result,borders=borders,jaw=tip.get('jaw'),tip_m=point)


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as camera:
        yield camera


if __name__=='__main__':
    with patch.multiple(work,SHAPE=window.SHAPE,observe=measure):
        work.worker()
