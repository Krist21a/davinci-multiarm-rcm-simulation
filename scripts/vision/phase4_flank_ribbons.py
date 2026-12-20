"""Optical veto from the two natural perimeter transitions on either side of a masked tip."""
import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

import phase4_flank_stability as surface
from phase4_material_transport import project,require,validate,fingerprint,local
from phase4_plain_read import face,wall

LEVELS = ('outer','inner')
SIDES = surface.SIDES
BINS = (3,4,5,6,7)


def grid(axes,shape):
    origin,frame,pitch = surface.basis(axes)
    uv = project(origin)
    delta = project(origin+.001*pitch*frame[0])-uv
    scale = float(np.linalg.norm(delta))
    require(scale>10.)
    e = delta/scale
    half = int(np.ceil(11.*scale))
    x,y = np.rint(uv).astype(int)
    require(min(x,y,shape[1]-x-1,shape[0]-y-1)>half)
    box = np.s_[y-half:y+half+1,x-half:x+half+1]
    b,a = np.mgrid[y-half:y+half+1,x-half:x+half+1]
    along = ((a-uv[0])*e[0]+(b-uv[1])*e[1])/scale
    cross = ((b-uv[1])*e[0]-(a-uv[0])*e[1])/scale
    return box,along,cross,scale


def transitions(labels,ok,pair):
    result = []
    for i in (0,1):
        a,b = (np.s_[:-1,:],np.s_[1:,:]) if not i else (np.s_[:,:-1],np.s_[:,1:])
        p,q = pair
        edge = ((labels[a]==p)&(labels[b]==q))|((labels[b]==p)&(labels[a]==q))
        y,x = np.nonzero(edge&ok[a]&ok[b])
        result.append(np.column_stack((y+.5*(1-i),x+.5*i)))
    return np.concatenate(result)


def compare(a,b,regions,scale):
    """Symmetric distances and fraction of displaced edge samples. No fit to a measured width."""
    sizes = [[int(region[tuple(np.floor(x).astype(int).T)].sum()) for region in regions] for x in (a,b)]
    shared = [k for j,k in enumerate(BINS) if min(v[j] for v in sizes)>=.5*scale]
    if len(shared)<3:
        return dict(counts=sizes,shared=shared,distances=None,stable=False)
    keep = np.logical_or.reduce(regions)
    p,q = [x[keep[tuple(np.floor(x).astype(int).T)]] for x in (a,b)]
    d = np.r_[cKDTree(a).query(q)[0],cKDTree(b).query(p)[0]]
    distances = dict(peak=float(np.max(d)),mean=float(np.mean(d)),changed=float(np.mean(d>0.)))
    return dict(counts=sizes,shared=shared,distances=distances,
                stable=distances['peak']<=1. and distances['mean']<=.5)


def observe(references,now,axes):
    """Mask the union of all three metal silhouettes before finding either boundary."""
    require(len(references)==2)
    images = [*references,now]
    for f in images:
        validate(f)
    ids = [fingerprint(f) for f in images]
    require(len(set(ids))==3)
    box,along,cross,scale = grid(axes,now[1].shape)
    rgb = [f[0][box] for f in images]
    unmasked = ~binary_dilation(np.logical_or.reduce([local.metal(x) for x in rgb]),np.ones((7,7),bool))
    labels = [face(x).astype(int)+2*wall(x) for x in rgb]
    result = {}
    for key,pair in zip(LEVELS,((0,2),(1,2)),strict=True):
        lines = [transitions(x,unmasked,pair) for x in labels]
        sides = {}
        for name,sign in zip(SIDES,(-1.,1.),strict=True):
            regions = [((abs(sign*along-i)<.5)&(abs(cross)<2.5)) for i in BINS]
            sides[name] = [compare(p,lines[2],regions,scale) for p in lines[:2]]
        result[key] = sides
    votes = evaluate(result,scale)
    return dict(images=ids,scale=scale,levels=result,votes=votes,authority=False)


def evaluate(result,scale):
    require(list(result)==list(LEVELS) and scale>10.)
    shared = {side:set(BINS) for side in SIDES}
    votes = {}
    for k,sides in result.items():
        require(list(sides)==list(SIDES))
        choices = []
        for side,seq in sides.items():
            require(len(seq)==2)
            for r in seq:
                sizes = r['counts']
                require(np.shape(sizes)==(2,len(BINS)) and min(map(min,sizes))>=0)
                ids = [k for j,k in enumerate(BINS) if min(v[j] for v in sizes)>=.5*scale]
                d = r['distances']
                require(ids==r['shared'] and (len(ids)>=3)==(d is not None))
                if d:
                    require(0.<=d['mean']<=d['peak'] and 0.<=d['changed']<=1.)
                valid = bool(d and d['peak']<=1. and d['mean']<=.5)
                require(valid==r['stable'])
                choices.append(valid)
                shared[side].intersection_update(ids)
        votes[k] = all(choices)
    return dict(layers=votes,shared={k:sorted(s) for k,s in shared.items()},
                stable=all(votes.values()) and all(len(s)>=3 for s in shared.values()))
