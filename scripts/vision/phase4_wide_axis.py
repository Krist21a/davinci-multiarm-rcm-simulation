"""Optical axis of the measured stock at one fixed REVIEW station, in camera coordinates."""
import math

import numpy as np

import phase4_wide_curve as curve
from phase4_wide_curve import CROP,CENTRE,SHAPE,face,point,require,Unreadable


def fit(inputs):
    """Fit inverse axial depth against perpendicular pixel distance on intact stock only."""
    rgb,z,valid = inputs
    require(rgb.shape==(*SHAPE,3) and z.shape==valid.shape==SHAPE and np.array_equal(valid,z>0.)
            and np.isfinite(z).all() and np.min(z)>=0. and np.max(z)<=.30)
    mask = face(rgb[CROP])
    mid,base,a,z0 = curve.fixed_edge(mask,z)
    c,s = math.cos(a),math.sin(a)
    y,x = np.nonzero(mask)
    y,x = y+224,x+384
    u = c*(x-mid)+s*(y-base)-CENTRE
    d = s*(x-mid)-c*(y-base)+.5
    keep = (abs(u)<4.)&(d>0.)&(d<33.)
    u,d = u[keep],d[keep]
    depths = z[y[keep],x[keep]].astype(float)*1000.
    require(len(u)>=160 and (depths>100.).all() and (depths<170.).all() and 22.<d.max()<32.)
    X = np.column_stack([np.ones_like(d),d,u])
    coef,_,rank,_ = np.linalg.lstsq(X,1./depths,rcond=None)
    residual = depths-1./(X@coef)
    origin = float(1./coef[0])
    gradient = float(coef[1]/coef[0])
    require(rank==3 and 100.<origin<170. and abs(origin-z0)<1. and 0.<gradient<.01
            and .25<=np.std(residual)<=.85)
    return dict(origin_mm=origin,gradient=gradient,rms_mm=float(np.sqrt(np.mean(residual**2))),
                count=len(d),x=mid,y=base,angle=a)


def calibration(rows):
    require(len(rows)==4)
    result = {k:float(np.median([r[k] for r in rows])) for k in ('origin_mm','gradient','x','y','angle')}
    require(100.<result['origin_mm']<170. and 0.<result['gradient']<.01)
    return result


def project(data,axis):
    """Intersect the two measured image extents with the pre-calibrated optical slope."""
    require(0.<axis['gradient']<.01 and 100.<axis['origin_mm']<170. and len(data['banks'])==2)
    a = data['angle']
    mid,base = data['x'],data['y']
    z = axis['origin_mm']
    require(abs(data['z_mm']-z)<1. and abs(a-axis['angle'])<.01
            and math.hypot(mid-axis['x'],base-axis['y'])<1.)
    c,s = math.cos(a),math.sin(a)
    estimates = []
    for j,b in enumerate(data['banks']):
        require(b['margin_mm']>2. and b['face']>=10 and b['wall']>=5 and b['background']>=6
                and abs(b['offset_mm'])<=.45 and 5.<b['lip_px']<32.)
        u = CENTRE+2*j-1.
        def at(h):
            depth = z/(1.+axis['gradient']*(h+.5))
            return point(mid+c*u+s*h,base+s*u-c*h,depth)
        length = float(np.linalg.norm(at(b['lip_px'])-at(-.5)))
        require(1.<length<13.5 and abs(length-b['length_mm'])<=1.)
        estimates.append(dict(b,raw_length_mm=b['length_mm'],length_mm=length))
    return dict(data,banks=estimates)


def measurement(obs,axis):
    """Never turn an unknown into a valid surface, even on a perfect optical fit."""
    require(obs['bound'] is True and obs['surface'] in ('CONTINUOUS','GAP')
            and curve.classify(obs['measurement'])==obs['surface'])
    return dict(obs,measurement=project(obs['measurement'],axis))


def progress(first,now,axis):
    return curve.progress(measurement(first,axis),measurement(now,axis))
