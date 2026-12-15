"""Closed WORK profile with sloped silhouette occlusion and two more measured sections."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_closed_surface_channel as original
from phase4_closed_surface import face, require, contour, FOCAL


def clipped(inputs,rows):
    """A notch cut into the left outline must be bordered by visible, valid skin."""
    rgb,z,valid = inputs
    y = rows[:,2].astype(int)
    x = (rows[:,0]-.5).astype(int)
    skin = face(rgb[y,x][None,:,:])[0]
    # A sloping edge can be partly hidden while still moving left.
    # Use departure from its secant over the distal 23-row interval.
    notch = rows[:23,0]-np.linspace(rows[0,0],rows[22,0],23)
    if notch.max()<2. or not skin[:23][notch>=2.].any():
        return np.zeros(len(rows),bool)
    peak = int(notch.argmax())
    require(skin[peak])
    lo,hi = peak,peak+1
    while lo>0 and skin[lo-1]:
        lo -= 1
    while hi<len(rows) and skin[hi]:
        hi += 1
    require(6<=hi-lo<=16 and hi<=22 and lo>0)
    region = np.zeros(len(rows),bool)
    region[lo:hi] = True
    depths = z[y[region],x[region]]
    require(valid[y[region],x[region]].all() and np.all((.10<depths) & (depths<.17)))
    return region


def tool(inputs,ref,rough_m,profile):
    sections = contour.sections(*inputs,ref)
    rows = sections[contour.FIT]
    hidden = clipped(inputs,rows)
    model = np.asarray(profile,dtype=float)
    tip = np.asarray(rough_m,dtype=float)*1000.
    require(model.shape==(len(contour.LEVELS)+4,3) and np.max(abs(model))<12.
            and tip.shape==(3,) and 100.<tip[2]<160. and np.isfinite(tip).all())
    left,right,y,_,n = rows.T
    require(np.all((n>0) & (right-left>=n)) and np.all(np.diff(y)==-1))
    index = np.arange(3,75)
    right_ok = (index>=20) & (index<=39)
    # The profile fit includes mean depths up to a height of 1.55 mm.
    depth_ok = (index<=41) & (right-left==n) & ~hidden
    samples = int(n[depth_ok].sum())
    require(depth_ok.sum()>=20 and samples>=720)
    scale = FOCAL/tip[2]
    weights = np.column_stack([(~hidden)*scale/.32,right_ok*scale/.32,np.sqrt(n)*depth_ok/.55])

    def residual(point):
        return contour.targets(rows,point)-contour.features(y,point)@model

    start = tip.copy()
    for _ in range(8):
        jac = np.stack([(residual(tip+e)-residual(tip-e))/.0002 for e in np.eye(3)*.0001],axis=-1)
        change,_,rank,_ = np.linalg.lstsq((jac*weights[...,None]).reshape(-1,3),
                                         -(residual(tip)*weights).ravel(),rcond=None)
        tip += change
        require(rank==3 and np.linalg.norm(tip-start)<=.25)
        if np.linalg.norm(change)<1.e-6:
            break
    err = residual(tip)
    gap = err[hidden,0]*scale
    if hidden.any():
        require(gap.min()>=-5. and gap.max()<.60 and (gap < -1.).sum()>=4)
    h = (719.5-y[depth_ok])*tip[2]/FOCAL-tip[1]
    require(h.min()>=contour.LEVELS[0] and h.max()<=1.55)
    rms = [float(np.sqrt(np.mean(v*v))) for v in
           (err[~hidden,0]*scale,err[right_ok,1]*scale,err[depth_ok,2])]
    require(np.linalg.norm(change)<.001 and max(rms[:2])<.60 and rms[2]<.22)
    return dict(tip_m=(tip*.001).tolist(),samples=samples,complete=int(depth_ok.sum()),
                rms=rms,hidden=int(hidden.sum()))


@contextmanager
def channel(offsets,fit):
    with patch.object(original.work,'__file__',__file__),original.work.channel(offsets,fit) as reader:
        yield reader


if __name__=='__main__':
    fixed = original.calibration()
    with patch.object(original.sensor,'tool',tool), patch.object(
            original.work,'observe',lambda arrays,constants:original.sensor.observe(
                arrays,original.previous.BASE(arrays,constants),fixed)):
        original.work.worker()
