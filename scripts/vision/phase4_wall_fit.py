"""Fit the exposed unprinted entry wall on both sides of the optical midline."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_first_once as original
from phase4_first_once import stage,work,window,require

control = stage.contour.exposed_wall
wall = stage.contour.tip.wall


def fit(du,dy,z,old):
    """Depth at the original center ray. Use independent physical pixels only."""
    require(du.shape==dy.shape==z.shape and z.ndim==1 and np.isfinite([du,dy,z]).all()
            and .10<old<.16 and np.max(abs(du))<=24)
    sides = []
    for side in (-1,1):
        mask = du*side>=10.
        require(mask.sum()>=24 and np.unique(du[mask]).size>=5)
        values = z[mask]
        require(.10<values.mean()<.16 and values.std()<.0012)
        sides.append(float(values.mean()))
    require(abs(sides[0]-sides[1])<=.00035)
    design = np.column_stack((np.ones_like(du),du,dy))
    result,_,rank,_ = np.linalg.lstsq(design,z,rcond=None)
    current = float(result[0])
    scatter = float((design@result-z).std())
    require(rank==3 and scatter<.0012 and .10<current<.16 and abs(current-old)<=.00035
            and max(abs(x-current) for x in sides)<=.00035)
    return current,dict(samples=len(z),side_depth_m=sides,scatter_mm=scatter*1000.,
                        change_mm=(current-old)*1000.)


def bilateral(rgb,z,valid,axis):
    obs = control(rgb,z,valid,axis)
    u,d = np.meshgrid(np.arange(-24,25),np.arange(155,-1,-1))
    x,y = axis.pixels(u+2,d)
    pixels = rgb[y,x]
    skin,rim = stage.contour.face(pixels),wall(pixels)
    edge = 155-skin.argmax(0)
    width = 155-(skin|rim).argmax(0)-edge
    level,span = obs['edge_px'],obs['rim_px']
    eligible = (width>=8)&(width<=18)&(abs(edge-level)<=4)
    inside = eligible & rim & (d>=edge+2) & (d<edge+width-1)
    good = inside & valid[y,x] & np.isfinite(z[y,x])
    for side in (-1,1):
        flank = (u*side>=10)
        require((flank & good).sum()>=.85*(flank & inside).sum())
    # Rotation to the calibrated sensor grid can round neighbouring rays onto the same pixel.
    _,index = np.unique(y[good]*1920+x[good],return_index=True)
    point = np.asarray(obs['front_m'],float)
    require(point.shape==(3,) and np.isfinite(point).all() and len(index)>=48)
    depth,info = fit(u[good][index],d[good][index]-level-.5*span,
                     z[y[good][index],x[good][index]].astype(float),point[2])
    return dict(obs,front_m=(point*(depth/point[2])).tolist()),info


def measure(inputs,constants,geometry):
    base = original.measure(inputs,constants,geometry)
    if not base.get('observed') or base.get('state')!='near':
        return dict(control=base,estimate=None,quality=None)
    quality = []
    def estimate(*args):
        value,info = bilateral(*args)
        quality.append(info)
        return value
    try:
        with patch.object(stage.contour,'exposed_wall',estimate):
            current = original.measure(inputs,constants,geometry)
        require(len(quality)==1 and current.get('observed') and current.get('state')=='near'
                and current['jaw']==base['jaw']=='closed')
    except (ValueError,KeyError,TypeError,IndexError,ArithmeticError,np.linalg.LinAlgError):
        return dict(control=base,estimate=None,quality=None)
    return dict(control=base,estimate=current,quality=quality[0])


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as camera:
        yield camera


if __name__=='__main__':
    fixed = original.landmark.surface.calibration()
    with ThreadPoolExecutor(1) as pool:
        pool.submit(lambda: None).result()
        with patch.multiple(work,SHAPE=window.SHAPE,observe=lambda a,c:measure(a,c,fixed),
                            Observer=lambda constants:window.overlap.Checked(constants,pool)):
            work.worker()
