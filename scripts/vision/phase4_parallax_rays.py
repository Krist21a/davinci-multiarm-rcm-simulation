"""Predict a contour by comparing foreground and sheet depth on the same source ray."""
import numpy as np

from phase4_parallax_edge import (lines,measure,pose,grid,ranked,excursion,project,edges,crossings,
                                  require,LEVELS,HOME,F)


def plane_depth(chart,source):
    require(chart.shape==source.shape and chart.ndim==3 and chart.shape[-1]==3 and
            np.isfinite(chart).all() and np.isfinite(source).all() and (source[:,:,2]>0.).all())
    n = np.cross(chart[0,-1]-chart[0,0],chart[-1,0]-chart[0,0])
    length = np.linalg.norm(n)
    require(length>1.e-8)
    n /= length
    distance = chart[0,0]@n
    require(distance>0. and abs(chart@n-distance).max()<1.e-8)
    cosine = (source/source[:,:,2:])@n
    require(cosine.min()>.15)
    return distance/cosine


def predict(z,chart,reference,offset):
    require(np.shape(reference)==(len(LEVELS),2) and np.isfinite(reference).all())
    c = np.asarray(offset,float)
    require(c.shape==(3,) and np.isfinite(c).all())
    front = np.array(reference)[:,1,None,None]
    alpha = (front-c[2])/(chart[:,:,2:]-c[2])
    require(np.all((0.<alpha)&(alpha<1.)))
    source = c+alpha*(chart-c)
    return crossings(z,source,plane_depth(chart,source))


def evaluate(z,chart,rig,home,goals):
    r,t = pose(HOME,rig,home)
    initial = measure(z,chart)
    require(initial is not None)
    values = []
    for q in goals:
        Q,T = pose(q,rig,home)
        shift = (T-t)@r
        image = project(((chart@r.T+t)-T)@Q)
        margin = float(np.minimum(image,np.asarray(SIZE)-1.-image).min())
        readings = predict(z,chart,initial,shift) if margin>=64. else None
        values.append(dict(q=q,edge=edges(readings),margin=margin,shift_mm=(shift*1000.).tolist()))
    return dict(initial=edges(initial),readings=values)
