"""Measure left grasper travel from native jaw texture in a stationary WORK camera.

Only RGB-D, the loaded optical axis and prior image estimates enter this module.
The two patches estimate one rigid translation. Neither measures material motion.
"""
from copy import deepcopy

import numpy as np
from scipy import ndimage

from phase4_open_visible_entry import metal
from phase4_slit_entrance import F,C,SHAPE
from phase4_uneven_reader import side,require
from phase4_uneven_response import forecast

BANDS = {'joint':(140,260),'teeth':(20,140)}
GRID = np.arange(-50,51)*.04  # mm. Search both ways, including beyond the allowed movement.


def surface(pixels):
    rgb,z,ok = pixels
    require(rgb.shape==(*SHAPE,3) and rgb.dtype==np.uint8 and z.shape==ok.shape==SHAPE
            and z.dtype==np.float32 and ok.dtype==bool and np.isfinite(z).all() and np.array_equal(z>0,ok))
    labels,_ = ndimage.label(metal(rgb)&ok,np.ones((3,3)))
    components = []
    for j in np.unique(labels[:,0]):
        if j:
            y,x = np.nonzero(labels==j)
            if len(x)>=2000 and 260<x.max()<SHAPE[1]*.75 and y.max()<SHAPE[0]/2:
                components.append((j,int(x.max())))
    if len(components)!=1:
        return None
    j,end = components[0]
    core = ndimage.binary_erosion(labels==j,iterations=2)
    return end,core,rgb.mean(axis=2,dtype=np.float32),z


def peak(values):
    scores = np.asarray(values,float)
    require(scores.shape==GRID.shape and np.isfinite(scores).all())
    j = int(scores.argmax())
    if j in (0,len(GRID)-1) or scores[j]<.70:
        return None
    # A shoulder of the same broad optimum is not a competing alignment.
    other = (scores>=np.r_[-np.inf,scores[:-1]])&(scores>=np.r_[scores[1:],-np.inf])
    other &= np.abs(np.arange(len(GRID))-j)>3
    rival = float(np.max(scores[other],initial=-1.))
    a,b,c = scores[j-1:j+2]
    if b-rival<.05 or 2*b-a-c<1.e-6:
        return None
    return dict(mm=float(GRID[j]+.02*(c-a)/(2*b-a-c)),correlation=float(b),margin=float(b-rival))


def match(first,now,u,band):
    end,core,gray,z = first
    _,mask,target,depth = now
    left,right = end-band[1],end-band[0]
    y,x = np.nonzero(core[:,left:right])
    x += left
    if len(x)<800 or np.min(z[y,x])<.010:
        return None
    src = gray[y,x].astype(float)
    distance = z[y,x].astype(float)*1000.
    # Perspective projection per ray, with actual optical surface depth. A single
    # depth for the sheet or shaft would bias this oblique moving jaw.
    dx,dy = -F*u[:2,None]+(C[:,None]-np.array([x,y]))*u[2]
    def score(d):
        denom = distance+d*u[2]
        xx,yy = x+dx*d/denom,y+dy*d/denom
        v,w = np.floor(xx).astype(int),np.floor(yy).astype(int)
        inside = (v>=0)&(w>=0)&(v+1<SHAPE[1])&(w+1<SHAPE[0])
        i = np.flatnonzero(inside)
        a,b = v[i],w[i]
        i = i[mask[b,a]&mask[b+1,a]&mask[b,a+1]&mask[b+1,a+1]
              &(np.abs(1000.*depth[b,a]-denom[i])<3.)]
        if len(i)<max(600,len(src)*.55):
            return -1.
        a,b = v[i],w[i]
        h,k = xx[i]-a,yy[i]-b
        value = ((1-k)*((1-h)*target[b,a]+h*target[b,a+1])
                 +k*((1-h)*target[b+1,a]+h*target[b+1,a+1]))
        p,q = src[i]-src[i].mean(),value-value.mean()
        norm = np.sqrt(np.sum(p*p)*np.sum(q*q))
        return float(np.sum(p*q)/norm) if norm>1.e-8 else -1.
    return peak([score(d) for d in GRID])


def measure(first,now,axis):
    u = np.asarray(axis,float)
    require(u.shape==(3,) and np.isfinite(u).all() and abs(np.linalg.norm(u)-1.)<1.e-5 and u[0]<-.7)
    estimates = {}
    if first is not None and now is not None:
        estimates = {name:match(first,now,u,band) for name,band in BANDS.items()}
    mm = None
    if estimates and all(x is not None for x in estimates.values()):
        a,b = [x['mm'] for x in estimates.values()]
        if abs(a-b)<=.05:
            mm = (a+b)/2.
    return dict(patches=estimates,mm=mm,authority=False)


def substitute(original,pair):
    """Keep both direction checks, repeated estimates and the old stop conditions."""
    if forecast(original) is None:
        return None
    require(len(pair)==2 and all(r['authority'] is False for r in pair))
    revised = deepcopy(original)
    for v,r in zip(revised['views'],pair,strict=True):
        x = r['mm']
        if x is None or not np.isfinite(x) or x<=.12 or side(x-v['estimate'][1])!=original['side']:
            return None
        v['estimate'][0] = x
        v['offsets'][0] = x-v['estimate'][1]
    if abs(pair[0]['mm']-pair[1]['mm'])>.01:
        return None
    return forecast(revised)
