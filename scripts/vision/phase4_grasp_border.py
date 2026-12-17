"""Read the observed contour beside an angled grasper on an unprinted P1 exposure."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_wall_fit as original
import phase4_span_plane as depth_fit
from phase4_wall_fit import stage,window,work,require

near = original.original.near.previous


def visible_span(rgb,depth,valid,axis,record=None,patches=None):
    """Keep every usable original patch. Follow measured per-row edges only on a clipped patch."""
    levels = np.add.outer(stage.LEVELS,np.arange(-3,4))
    u,d = np.meshgrid(np.arange(-270,271),levels.ravel())
    x,y = axis.pixels(u,d)
    pixels = stage.face(rgb[y,x])
    require(pixels[:,270].all())
    values = []
    for sign in (-1,1):
        side = pixels[:,270::sign]
        require((~side).any(1).all())
        edge = (np.argmax(~side,axis=1)-1).reshape(levels.shape)
        mid = np.median(edge,axis=1).astype(int)
        require((mid>80).all() and (mid<265).all())

        def patch_at(origin):
            delta = sign*(origin-np.arange(6,22))
            ix,iy = axis.pixels(delta,levels[:,:,None])
            z = depth[iy,ix]
            skin = stage.face(rgb[iy,ix].reshape(len(mid),-1,3)).reshape(z.shape)
            return ix,iy,z,skin,skin & valid[iy,ix] & np.isfinite(z)

        ix,iy,z,skin,good = patch_at(mid[:,None,None])
        clipped = good.mean((1,2))<=.85
        if clipped.any():
            # A dropout on visible material does not justify shifting the sample.
            require((skin[clipped].mean((1,2))<=.85).all() and (edge[clipped]>80).all()
                    and (edge[clipped]<265).all() and (np.ptp(edge[clipped],axis=1)>0).all()
                    and np.array_equal(mid[clipped],edge[clipped,3]) and good[clipped,3,7].all())
            ax,ay,az,_,ag = patch_at(edge[:,:,None])
            require((ag[clipped].mean((1,2))>.85).all()
                    and np.array_equal(ix[clipped,3,7],ax[clipped,3,7])
                    and np.array_equal(iy[clipped,3,7],ay[clipped,3,7]))
            if record is not None:
                for j in np.flatnonzero(clipped):
                    record.append(dict(side=sign,level=stage.LEVELS[j],extent_px=int(np.ptp(edge[j])),
                        before=int(good[j].sum()),after=int(ag[j].sum()),total=int(ag[j].size)))
            ix[clipped],iy[clipped] = ax[clipped],ay[clipped]
            z[clipped],good[clipped] = az[clipped],ag[clipped]
        if patches is not None:
            patches.append((ix,iy,z,good))
        require((good.mean((1,2))>.85).all())
        points = []
        for j in range(len(mid)):
            samples = z[j][good[j]]
            require(.10<samples.mean()<.17 and samples.std()<.0015)
            points.append(stage.lift(ix[j,3,7],iy[j,3,7],float(np.median(samples))))
        values.append(points)
    return values


def planes(rgb,depth,valid,axis,control):
    patches = []
    baseline = visible_span(rgb,depth,valid,axis,patches=patches)
    require(np.shape(control)==(2,6,3) and np.array_equal(baseline,control))
    values,quality = [],[]
    for ix,iy,z,good in patches:
        side = []
        for j in range(len(stage.LEVELS)):
            old = float(np.median(z[j][good[j]]))
            value,info = depth_fit.depth_at_ray(ix[j],iy[j],z[j],good[j],old)
            side.append(stage.lift(ix[j,3,7],iy[j,3,7],value))
            quality.append(info)
        values.append(side)
    return values,quality


def measure(inputs,constants,geometry):
    with patch.object(near,'visible_span',visible_span),patch.object(depth_fit,'planes',planes):
        return depth_fit.measure(inputs,constants,geometry)


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as camera:
        yield camera


if __name__=='__main__':
    fixed = original.original.landmark.surface.calibration()
    with ThreadPoolExecutor(1) as pool:
        pool.submit(lambda: None).result()
        with patch.multiple(work,SHAPE=window.SHAPE,observe=lambda a,c:measure(a,c,fixed),
                            Observer=lambda constants:window.overlap.Checked(constants,pool)):
            work.worker()
