"""Refine a closed-blade depth along its observed ray using a second metal strip."""
import numpy as np

import phase4_closed_sections as original
from phase4_closed_sections import contour, require, FOCAL


def strip(sections):
    rows = np.asarray(sections,dtype=float)
    require(rows.shape==(contour.ROWS,5) and np.isfinite(rows).all())
    left,right,y,z,n = rows[41:53].T
    require(np.all((n>0) & (right-left>=n) & (z>100.) & (z<160.)) and np.all(np.diff(y)==-1))
    full = (right-left==n)
    require(full.sum()>=10 and n[full].sum()>=400)
    return rows[41:53][full]


def design(y,tip):
    q = (719.5-y)/FOCAL
    height = q*tip[2]-tip[1]
    require(np.isfinite(height).all() and height.min()>=1.20 and height.max()<=2.15)
    u = (height-1.65)/.50
    slope = (q-.093)*60.
    cubic = np.column_stack((np.ones(len(q)),u,u**2,u**3))
    return np.column_stack((cubic,slope[:,None]*cubic))


def fuse(rows,initial,coefficients):
    """The image ray stays fixed. No pose prior or presumed distance to the sheet."""
    model = np.asarray(coefficients,dtype=float)
    point = 1000.*np.asarray(initial['tip_m'],dtype=float)
    support = initial['samples']
    require(model.shape==(8,) and np.isfinite(model).all() and point.shape==(3,)
            and np.isfinite(point).all() and 100.<point[2]<160. and support>=720)
    y,z,n = rows[:,2:].T
    direction = point/point[2]
    estimate = point
    for step in range(8):
        observations = z-design(y,estimate)@model
        diff = np.average(observations,weights=n)-point[2]
        require(abs(diff)<.10)
        target = point+direction*(diff*n.sum()/(support+n.sum()))
        delta = np.linalg.norm(target-estimate)
        estimate = target
        if delta<1.e-6:
            break
    residual = z-design(y,estimate)@model-estimate[2]
    rms = float(np.sqrt(np.mean(residual**2)))
    require(delta<1.e-6 and rms<.22)
    return estimate,dict(rows=len(rows),pixels=int(n.sum()),iterations=step+1,
                         depth_delta_mm=float(estimate[2]-point[2]),rms_mm=rms)


def refine(sections,hidden,rough_m,profile,initial,coefficients):
    tip,extra = fuse(strip(sections),initial,coefficients)
    require(np.linalg.norm(tip-1000.*np.asarray(rough_m))<=.25)
    rows = sections[contour.FIT]
    left,right,y,_,n = rows.T
    scale = FOCAL/tip[2]
    residual = contour.targets(rows,tip)-contour.features(y,tip)@profile
    idx = np.arange(3,75)
    depth = (idx<=41) & (right-left==n) & ~hidden
    height = (719.5-y[depth])*tip[2]/FOCAL-tip[1]
    require(height.min()>=contour.LEVELS[0] and height.max()<=1.55)
    if hidden.any():
        gap = residual[hidden,0]*scale
        require(gap.min()>=-5. and gap.max()<.60 and (gap < -1.).sum()>=4)
    rms = [float(np.sqrt(np.mean(v*v))) for v in (residual[~hidden,0]*scale,
           residual[(idx>=20) & (idx<=39),1]*scale,residual[depth,2])]
    require(max(rms[:2])<.60 and rms[2]<.22)
    return dict(initial,tip_m=(tip*.001).tolist(),rms=rms,extension=extra,distal_m=initial['tip_m'])


def tool(inputs,ref,rough_m,profile,coefficients):
    initial = original.tool(inputs,ref,rough_m,profile)
    sections = contour.sections(*inputs,ref)
    hidden = original.clipped(inputs,sections[contour.FIT])
    return refine(sections,hidden,rough_m,profile,initial,coefficients)
