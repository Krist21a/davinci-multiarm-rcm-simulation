"""Same-image foreground test for partially hidden columns of the uncut entrance."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
import phase4_open_arrival as eye
from phase4_open_arrival import chart,wall,metal,window,work,station

original_fit = eye.front_fit


def mixed(eligible,depth,valid,blade,rim):
    """A majority of blade pixels and a separate, farther wall in a single strip."""
    if not eligible or not valid.all() or not (blade|rim).all() or (blade&rim).any():
        return None
    if 2*blade.sum()<=len(blade) or min(blade.sum(),rim.sum())<3:
        return None
    gap = float(1000.*(np.median(depth[rim])-np.median(depth[blade])))
    if not np.isfinite(gap) or gap<=3.:
        return None
    return dict(metal=int(blade.sum()),wall=int(rim.sum()),gap_mm=gap)


def identify(rgb,z,valid,ref):
    u,d = np.meshgrid(np.arange(-44,45),np.arange(155,-1,-1))
    x,y = ref.pixels(u+2,d)
    pixels = rgb[y,x]
    skin,rim,blade = chart.face(pixels),wall.wall(pixels),metal(pixels)
    edge = 155-skin.argmax(0)
    width = 155-(skin|rim).argmax(0)-edge
    visible = (width>=8)&(width<=18)&(edge>=85)&(edge<=110)
    stats = []
    for j in np.flatnonzero(visible):
        if j==0 or j==len(visible)-1 or visible[j-1] and visible[j+1]:
            continue
        strip = (d[:,j]>=edge[j]+1)&(d[:,j]<=edge[j]+width[j])
        rows,cols = y[strip,j],x[strip,j]
        _,ind = np.unique(rows*1920+cols,return_index=True)
        a,b = rows[ind],cols[ind]
        k = mixed(len(ind)>=8,z[a,b],valid[a,b],blade[strip,j][ind],rim[strip,j][ind])
        if k:
            stats.append(dict(k,column=int(u[0,j])))
    return stats


def compare(arrays,constants,fixed,calibrated):
    baseline = eye.measure(arrays,constants,fixed,calibrated)
    evidence = []
    def fit(rgb,z,valid,ref):
        evidence.extend(identify(rgb,z,valid,ref))
        hidden = [v['column'] for v in evidence]
        original = eye.centre
        def centre(u,edge,width,skin,occluded):
            # Keep raw depth, colors and original two-fit, support and residual checks.
            # Only deny visibility to columns supported by both color and depth.
            return original(u,edge,np.where(np.isin(u,hidden),0,width),skin,occluded)
        with patch.object(eye,'centre',centre):
            return original_fit(rgb,z,valid,ref)
    with patch.object(eye,'front_fit',fit):
        candidate = eye.measure(arrays,constants,fixed,calibrated)
    return dict(baseline=baseline,candidate=candidate,evidence=evidence)


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as reader:
        yield reader


if __name__=='__main__':
    fixed = station.base.model.calibration()
    calibrated = station.calibration()
    with patch.multiple(work,SHAPE=window.SHAPE,observe=lambda a,c:compare(a,c,fixed,calibrated)):
        work.worker()
