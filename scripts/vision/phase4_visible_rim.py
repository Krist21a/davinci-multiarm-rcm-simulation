"""Measure the visible rim separately when the opposite outer strip is fully occluded."""
from contextlib import contextmanager
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase4_continuation_view import window,work
import phase4_optical_tip_v2 as sensor
from phase4_optical_tip import datum,require,Unreadable,face,wall,lift

ESTIMATE = sensor.estimate


def visible(width):
    require(width.shape==(111,) and np.isfinite(width).all())
    a,b = width[:18],width[-18:]
    if np.count_nonzero(a)<=2:
        side,strip = 'right',b
    else:
        require(np.count_nonzero(b)<=2)
        side,strip = 'left',a
    require(np.all((strip>=8)&(strip<=18)) and np.ptp(strip)<=3.)
    return side,float(np.median(strip))


def front(rgb,depth,valid):
    axis = datum(rgb,depth,valid,36)
    u,d = np.meshgrid(np.arange(-55,56),np.arange(155,-1,-1))
    x,y = axis.pixels(u,d)
    require(x.min()>=0 and x.max()<1920 and y.min()>=0 and y.max()<1440)
    pixels = rgb[y,x]
    skin,rim = face(pixels),wall(pixels)
    first = 155-skin.argmax(0)
    width = (155-(skin|rim).argmax(0))-first
    require(np.median(width[abs(u[0])>=38])<8)
    side,span = visible(width)
    # Directly observe a full outer strip in colour and depth. Its width is not a slit location.
    columns = (u>=38) if side=='right' else (u<=-38)
    strip = columns&(d>first+1)&(d<first+width-1)
    seen = strip&rim&valid[y,x]&np.isfinite(depth[y,x])
    require(seen.sum()>=.85*strip.sum() and seen.sum()>=72 and
            np.all((depth[y[seen],x[seen]]>.1)&(depth[y[seen],x[seen]]<.16)))
    centre = abs(u[0]-2)<8
    edge = float(np.median(first[centre]))
    require(14<=edge<=116 and np.std(first[centre])<3)
    patch = (d>edge-1)&(d<edge+span+2)&(abs(u-2)<9)&rim
    good = patch&valid[y,x]&np.isfinite(depth[y,x])
    require(good.sum()>=24 and good.sum()>=.85*patch.sum())
    z = depth[y[good],x[good]]
    require(.10<np.mean(z)<.16 and np.std(z)<.0012)
    c,s = math.cos(axis.angle),math.sin(axis.angle)
    along = edge+.5*span
    return dict(front_m=lift(axis.x+c*2+s*along,axis.y+s*2-c*along,float(z.mean(dtype=float))),
                wall_samples=int(len(z)),rim_px=span,edge_px=edge,side=side,outer_samples=int(seen.sum()))


def estimate(rgb,depth,valid,offsets):
    item = ESTIMATE(rgb,depth,valid,offsets)
    if item.get('jaw')=='closed' and 'tip_m' in item and 'front_m' not in item:
        try:
            item.update(front(rgb,depth,valid))
        except (Unreadable,np.linalg.LinAlgError):
            pass
    return item


def observe(arrays,constants):
    pixels = tuple(window.Window(a) for a in arrays)
    with patch.object(sensor,'estimate',estimate):
        item = ORIGINAL(pixels,constants)
    return item


ORIGINAL = work.observe


@contextmanager
def channel(offsets,fit):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(offsets,fit) as camera:
        yield camera


if __name__=='__main__':
    with patch.multiple(work,SHAPE=window.SHAPE,observe=observe):
        work.worker()
