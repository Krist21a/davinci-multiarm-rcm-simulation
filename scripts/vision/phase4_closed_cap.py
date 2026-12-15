"""Register the natural lower contour and two sides of a closed end effector."""
import numpy as np

import phase4_closed_sections as original
from phase4_closed_sections import contour, FOCAL, require


def boundary(inputs,sections,tip_mm):
    """Measure a vertical silhouette without relying on either side's slope."""
    rgb,z,valid = inputs
    centre = round(959.5-FOCAL*tip_mm[0]/tip_mm[2])
    bottom = int(sections[0,2])+1
    require(10<=centre<1910 and 16<=bottom<1438)
    x = np.arange(centre-9,centre+10)
    y = bottom-np.arange(-1,15)
    r,g,b = rgb[y[:,None],x].astype(np.int16).transpose(2,0,1)
    metal = (b>r+5) & (g>r-5) & (b>g+4) & (g<245) & (g>42)
    edge = metal.argmax(axis=0)
    require(np.all((edge>=1) & (edge<=9)))
    i = edge+np.arange(4)[:,None]
    require(metal[i,np.arange(len(x))].all())
    support = z[y[i],x]
    require(valid[y[i],x].all() and np.all((support>.10) & (support<.16)))
    return np.column_stack([x,y[edge]+.5])


def features(pixels,point):
    require(pixels.shape==(19,2) and np.isfinite(pixels).all()
            and np.all(np.diff(pixels[:,0])==1) and np.isfinite(point).all() and 100.<point[2]<160.)
    x,y = pixels.T
    u = (point[0]-(959.5-x)*point[2]/FOCAL)/.45
    h = point[1]-(719.5-y)*point[2]/FOCAL
    angle = (point[1]/point[2]-.093)*60.
    require(np.max(abs(u))<1.15 and np.max(abs(h))<.65 and abs(angle)<1.5)
    basis = np.column_stack([np.ones(len(x)),u,u*u,u**3,u**4,np.full(len(x),angle),angle*u])
    return basis,h


def landmarks(inputs,ref,rough_m,profile):
    initial = original.tool(inputs,ref,rough_m,profile)
    sections = contour.sections(*inputs,ref)
    rows = sections[contour.FIT]
    hidden = original.clipped(inputs,rows)
    tip = np.asarray(initial['tip_m'])*1000.
    return rows,hidden,boundary(inputs,sections,tip),initial


def solve(observed,rough_m,profile,coefficients):
    rows,hidden,pixels,initial = observed
    tip = np.array(initial['tip_m'])*1000.
    coarse = np.asarray(rough_m)*1000.
    model = np.asarray(coefficients,dtype=float)
    require(model.shape==(7,) and np.isfinite(model).all())
    left,right,y,_,n = rows.T
    index = np.arange(3,75)
    right_ok = (index>=20) & (index<=39)
    depth_ok = (index<=41) & (right-left==n) & ~hidden
    require(depth_ok.sum()>=20 and n[depth_ok].sum()==initial['samples']>=720)
    weights = np.sqrt(n[depth_ok])/.55
    scale = FOCAL/tip[2]

    def residual(point):
        err = contour.targets(rows,point)-contour.features(y,point)@profile
        x,h = features(pixels,point)
        return err,h-x@model

    def weighted(point):
        err,lower = residual(point)
        return np.concatenate((err[~hidden,0]*scale/.32,err[right_ok,1]*scale/.32,
                               err[depth_ok,2]*weights,lower*scale/.32))

    for i in range(8):
        jac = np.stack([(weighted(tip+e)-weighted(tip-e))/.0002 for e in np.eye(3)*.0001],axis=1)
        step,_,rank,_ = np.linalg.lstsq(jac,-weighted(tip),rcond=None)
        tip += step
        require(rank==3 and np.linalg.norm(tip-coarse)<=.25)
        if np.linalg.norm(step)<1.e-6:
            break
    require(np.linalg.norm(step)<.001)
    err,lower = residual(tip)
    scale = FOCAL/tip[2]
    if hidden.any():
        gap = err[hidden,0]*scale
        require(gap.min()>=-5. and gap.max()<.60 and (gap < -1.).sum()>=4)
    h = (719.5-y[depth_ok])*tip[2]/FOCAL-tip[1]
    require(h.min()>=contour.LEVELS[0] and h.max()<=1.55)
    rms = [float(np.sqrt(np.mean(v*v))) for v in
           (err[~hidden,0]*scale,err[right_ok,1]*scale,err[depth_ok,2],lower*scale)]
    require(max(rms[0],rms[1],rms[3])<.60 and rms[2]<.22)
    return dict(initial,tip_m=(tip*.001).tolist(),rms=rms[:3],distal_m=initial['tip_m'],
                cap=dict(columns=len(lower),rms_px=rms[3],iterations=i+1))


def tool(inputs,ref,rough_m,profile,coefficients):
    return solve(landmarks(inputs,ref,rough_m,profile),rough_m,profile,coefficients)
