"""Current-image far rim and two independent front fits for the first simulated arrival."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_open_visible_entry as start
from phase4_open_visible_entry import station,window,check,work,chart,metal,wall


def centre(u,edge,width,skin,occluded):
    check(np.array_equal(u,np.arange(-44,45)) and edge.shape==width.shape==u.shape
          and skin.shape==occluded.shape==(156,89))
    visible = (width>=8)&(width<=18)&(edge>=85)&(edge<=110)
    hidden = np.flatnonzero(~visible)
    check(24<=len(hidden)<=32 and np.all(np.diff(hidden)==1)
          and -31<=u[hidden[0]]<=-24 and -3<=u[hidden[-1]]<=1
          and visible[u>=2].all() and visible[u<=-32].all())
    # Split the TWO exposed sides into disjoint alternating columns. Both fits must
    # independently recover a centre consistent with the near-centre visible tangent.
    curves = []
    for parity in (0,1):
        keep = visible & (u%2==parity)
        check((keep & (u<=-32)).sum()>=6 and (keep & (u>=32)).sum()>=6)
        curve = np.polyval(np.polyfit(u[keep],edge[keep],2),u)
        check(np.max(abs(edge[visible]-curve[visible]))<=3. and np.max(abs(np.diff(curve)))<.5)
        curves.append(curve)
    check(np.max(abs(curves[0]-curves[1]))<=1.5)
    curve = np.mean(curves,axis=0)
    centre_px = float(curve[44])
    near = (u>=2)&(u<=12)
    tangent = float(np.polyfit(u[near],edge[near],1)[1])
    check(85.<=centre_px<=110. and abs(tangent-centre_px)<=2.)
    i = 155-np.where(visible,edge,np.rint(curve)).astype(int)+np.arange(4,11)[:,None]
    check((skin|occluded)[i,np.arange(len(u))].all()
          and occluded[i[:,hidden],hidden].mean()>=.90)
    return visible,centre_px,dict(fits_px=[float(c[44]) for c in curves],tangent_px=tangent)


def front_fit(rgb,z,valid,ref):
    u,d = np.meshgrid(np.arange(-44,45),np.arange(155,-1,-1))
    x,y = ref.pixels(u+2,d)
    pixels = rgb[y,x]
    skin,rim = chart.face(pixels),wall.wall(pixels)
    edge = 155-skin.argmax(0)
    width = 155-(skin|rim).argmax(0)-edge
    visible,level,fit_info = centre(u[0],edge,width,skin,metal(pixels))
    span = float(np.median(width[visible]))
    inside = visible & rim & (d>=edge+2) & (d<edge+width-1)
    good = inside & valid[y,x] & np.isfinite(z[y,x])
    means = []
    for selection in (u<=-32,u>=32,(u>=2)&(u<=12)):
        pick = selection & good
        check(pick.sum()>=.85*(selection & inside).sum())
        rays = np.unique(y[pick]*1920+x[pick])
        vals = z[rays//1920,rays%1920].astype(float)
        check(len(vals)>=48 and np.unique(u[pick]).size>=5 and vals.std()<.0012 and .10<vals.mean()<.16)
        means.append(float(vals.mean()))
    check(np.ptp(means)<=.00035)
    _,idx = np.unique(y[good]*1920+x[good],return_index=True)
    # Fit depth vs position within the actual rim, allowing its projected edge to curve.
    du = u[good][idx].astype(float)
    dy = (d-edge-.5*width)[good][idx]
    design = np.column_stack((np.ones_like(du),du,dy))
    values = z[y[good][idx],x[good][idx]].astype(float)
    fit,_,rank,_ = np.linalg.lstsq(design,values,rcond=None)
    scatter = float((values-design@fit).std())
    check(rank==3 and scatter<.0012 and .10<fit[0]<.16 and max(abs(means-fit[0]))<=.00035)
    point = chart.ray(ref,[2.,level+.5*span])*fit[0]
    return dict(front_m=point.tolist()),dict(fit_info,samples=len(idx),scatter_mm=scatter*1000.,
            side_depth_m=means,hidden_columns=int((~visible).sum()),level_px=level,span_px=span)


def measure(inputs,constants,geometry,calibrated):
    # Route by camera-space distance measured in this exposure. Never receive a
    # pose, a frame index, a target or a previous estimate in the camera worker.
    tool = station.measure(inputs,constants,geometry,calibrated)
    use_arrival = False
    if tool.get('observed') and tool['profiles']['station']['valid']:
        delta = np.subtract(tool['edge_m'],tool['tip_m'])
        use_arrival = .008<np.linalg.norm(delta)<.010
    with patch.object(station,'measure',lambda *args:tool):
        if use_arrival:
            with patch.object(start,'front_fit',front_fit):
                return dict(start.measure(inputs,constants,geometry,calibrated),arrival=True)
        return start.measure(inputs,constants,geometry,calibrated)


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as reader:
        yield reader


if __name__=='__main__':
    fixed = station.base.model.calibration()
    calibrated = station.calibration()
    with patch.multiple(work,SHAPE=window.SHAPE,observe=lambda images,c:measure(images,c,fixed,calibrated)):
        work.worker()
