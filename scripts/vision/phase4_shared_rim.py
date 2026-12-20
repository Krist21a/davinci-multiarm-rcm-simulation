"""Common perimeter translation from one interface. Test on the other interface, both directions."""
import numpy as np
from scipy.spatial import cKDTree

import phase4_flank_ribbons as rim
from phase4_flank_ribbons import (surface,local,wall,face,require,validate,project,fingerprint,
                                  binary_dilation,BINS,SIDES,LEVELS,grid,transitions)

MODES = ('normal','translation')


def sample_sets(a,b,regions):
    keep = np.logical_or.reduce(regions)
    return [x[keep[tuple(np.floor(x).astype(int).T)]] for x in (a,b)]


def stats(a,b,regions,delta):
    p,q = sample_sets(a,b,regions)
    if not len(p) or not len(q):
        return None
    dist = np.r_[cKDTree(b).query(p+delta)[0],cKDTree(a).query(q-delta)[0]]
    return dict(peak=float(np.max(dist)),mean=float(np.mean(dist)),changed=float(np.mean(dist>0.)))


def fit(a,b,regions,deltas):
    p,q = sample_sets(a,b,regions)
    if not len(p) or not len(q):
        return None
    a2b = cKDTree(b).query(p[None,:,:]+deltas[:,None,:])[0]
    b2a = cKDTree(a).query(q[None,:,:]-deltas[:,None,:])[0]
    loss = np.mean(np.hstack((a2b,b2a))**2,axis=1)
    index = int(loss.argmin())
    ties = deltas[np.isclose(loss,loss[index],atol=1.e-10,rtol=0.)]
    delta = deltas[index]
    return dict(delta=delta.tolist(),rms=float(np.sqrt(loss[index])),
                spread=float(np.max(np.linalg.norm(ties-delta,axis=1))))


def evaluate(result,scale,pitch):
    require(list(result)==list(LEVELS) and scale>10. and .70<pitch<1.10)
    choices = []
    shared = {name:set(BINS) for name in SIDES}
    for k,sources in result.items():
        require(len(sources)==2)
        for item in sources:
            registration = item['registration']
            require(list(item['checks'])==list(SIDES))
            if registration is None:
                choices.append(False)
                continue
            delta = np.array(registration['delta'],float)
            require(delta.shape==(2,) and np.isfinite(delta).all() and registration['spread']>=0.)
            choices.append(bool(np.linalg.norm(delta)*pitch/scale<=.12 and registration['spread']<=1.))
            for side,test in item['checks'].items():
                shared[side].intersection_update(test['shared'])
                s = test['distances']
                if s is not None:
                    require(0.<=s['mean']<=s['peak'] and 0.<=s['changed']<=1.)
                choices.append(bool(s and s['peak']<=1. and s['mean']<=.5))
    return dict(shared={k:sorted(s) for k,s in shared.items()},
                stable=all(choices) and all(len(s)>=3 for s in shared.values()))


def observe(references,now,axes):
    """Search symmetrically. Never align the left and right side separately or select a successful fit."""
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
    origin,frame,pitch = surface.basis(axes)
    dz = np.arange(-30,31,dtype=float)*.00001
    normal = (project(origin+dz[:,None]*frame[2])-project(origin))[:,::-1]
    bound = int(np.ceil(.30*scale/pitch))
    dx,dy = np.mgrid[-bound:bound+1,-bound:bound+1]
    offsets = dict(normal=normal,translation=np.column_stack((dx.ravel(),dy.ravel())))
    parts = {name:[(abs(sign*along-i)<.5)&(abs(cross)<2.5) for i in BINS]
             for name,sign in zip(SIDES,(-1.,1.),strict=True)}
    regions = [x for group in parts.values() for x in group]
    lines = {key:[transitions(x,unmasked,pair) for x in labels]
             for key,pair in zip(LEVELS,((0,2),(1,2)),strict=True)}
    out = {}
    for mode,deltas in offsets.items():
        data = {k:[] for k in LEVELS}
        for key,other in zip(LEVELS,LEVELS[::-1],strict=True):
            a,b = lines[key],lines[other]
            for i in range(2):
                est = fit(a[i],a[2],regions,deltas)
                checks = {}
                for name,tiles in parts.items():
                    measurement = rim.compare(b[i],b[2],tiles,scale)
                    delta = np.array(est['delta']) if est else None
                    checks[name] = dict(shared=measurement['shared'],distances=(
                        stats(b[i],b[2],tiles,delta) if est and len(measurement['shared'])>=3 else None))
                data[key].append(dict(registration=est,checks=checks))
        out[mode] = dict(levels=data,votes=evaluate(data,scale,pitch))
    return dict(images=ids,scale=scale,pitch=pitch,methods=out,authority=False)
