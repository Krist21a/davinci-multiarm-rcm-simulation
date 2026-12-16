"""Independent depth fits for twelve visible P1 border patches, with the native reader as control."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_wall_fit as fixed
from phase4_wall_fit import work,stage,require,window


def depth_at_ray(x,y,z,good,old):
    """Fit an affine depth over the original 7x16 patch, on distinct measured rays."""
    require(x.shape==y.shape==z.shape==good.shape==(7,16) and good.dtype==bool and good.mean()>.85)
    _,keep = np.unique(y[good]*1920+x[good],return_index=True)
    dx = x[good][keep]-x[3,7]
    dy = y[good][keep]-y[3,7]
    values = z[good][keep].astype(float)
    require(len(values)>=72 and np.isfinite(values).all() and np.all((.10<values)&(values<.17))
            and np.std(values)<.0015 and .10<old<.17)
    A = np.column_stack((np.ones(len(dx)),dx,dy))
    model,_,rank,_ = np.linalg.lstsq(A,values,rcond=None)
    depth = float(model[0])
    scatter = float(np.std(values-A@model))
    require(rank==3 and .10<depth<.17 and abs(old-depth)<=.00035 and scatter<.0015)
    return depth,dict(n=len(values),scatter_mm=scatter*1000.,change_mm=(depth-old)*1000.)


def planes(rgb,depth,valid,axis,control):
    # Match the native face and border selection exactly. No data cross the two sides.
    levels = np.add.outer(stage.LEVELS,np.arange(-3,4))
    u,d = np.meshgrid(np.arange(-270,271),levels.ravel())
    x,y = axis.pixels(u,d)
    mask = stage.face(rgb[y,x])
    require(mask[:,270].all() and np.shape(control)==(2,6,3))
    points,quality = [],[]
    for side,sign in enumerate((-1,1)):
        present = mask[:,270::sign]
        require((~present).any(1).all())
        edge = (np.argmax(~present,axis=1)-1).reshape(len(levels),7)
        mid = np.median(edge,axis=1).astype(int)
        require((mid>80).all() and (mid<265).all())
        ix,iy = axis.pixels(sign*(mid[:,None,None]-np.arange(6,22)),levels[:,:,None])
        z = depth[iy,ix]
        skin = stage.face(rgb[iy,ix].reshape(len(levels),-1,3)).reshape(z.shape)
        good = skin&valid[iy,ix]&np.isfinite(z)
        bank = []
        for i,baseline in enumerate(control[side]):
            require(good[i].mean()>.85)
            a,b = ix[i,3,7],iy[i,3,7]
            old = float(np.median(z[i][good[i]]))
            require(np.array_equal(baseline,stage.lift(a,b,old)))
            value,info = depth_at_ray(ix[i],iy[i],z[i],good[i],old)
            bank.append(stage.lift(a,b,value))
            quality.append(info)
        points.append(bank)
    return points,quality


def measure(inputs,constants,geometry):
    # Keep the complete original optical output, including any refusal. The alternative
    # cannot change another measurement, the reference image, or the cut decision.
    item = fixed.measure(inputs,constants,geometry)
    control = item['control']
    estimate = item['estimate'] if control.get('state')=='near' else control
    if not estimate or not estimate.get('observed') or 'borders' not in estimate:
        return dict(item,span=None)
    arrays = tuple(window.Window(a) for a in inputs)
    try:
        axis = stage.datum(*arrays,36)
        values,quality = planes(*arrays,axis,estimate['borders'])
    except (ValueError,KeyError,TypeError,IndexError,ArithmeticError,np.linalg.LinAlgError):
        return dict(item,span=None)
    return dict(item,span=dict(borders=values,quality=quality))


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as camera:
        yield camera


if __name__=='__main__':
    geometry = fixed.original.landmark.surface.calibration()
    with ThreadPoolExecutor(1) as pool:
        pool.submit(lambda:None).result()
        with patch.multiple(work,SHAPE=window.SHAPE,observe=lambda a,c:measure(a,c,geometry),
                            Observer=lambda c:window.overlap.Checked(c,pool)):
            work.worker()
