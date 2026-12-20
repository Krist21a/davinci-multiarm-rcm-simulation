"""Cross-predict visible wall transitions with a common planar isometry. No scale or per-side fit."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from phase4_shared_rim import (surface,local,rim,wall,face,require,validate,fingerprint,binary_dilation,
                               SIDES,LEVELS,BINS,grid)

MODES = ('shift','rigid')


def segments(label,allowed,pair):
    """Half-level contours. Retain only unambiguous cells with two crossings and no third label."""
    mask = allowed&((label==pair[0])|(label==pair[1]))
    inside = label==pair[1]
    cells = mask[:-1,:-1]&mask[1:,:-1]&mask[:-1,1:]&mask[1:,1:]
    corners = [inside[:-1,:-1],inside[:-1,1:],inside[1:,1:],inside[1:,:-1]]
    edges = np.stack([a!=b for a,b in zip(corners,corners[1:]+corners[:1],strict=True)],axis=2)
    y,x = np.nonzero(cells&(edges.sum(axis=2)==2))
    ids = np.nonzero(edges[y,x])[1].reshape(-1,2)
    offsets = np.array([[0.,.5],[.5,1.],[1.,.5],[.5,0.]])
    return np.column_stack((y,x))[:,None,:]+offsets[ids]


class Curve:
    def __init__(self,edges):
        self.edges = edges
        self.middle = edges.mean(axis=1)
        self.tree = cKDTree(self.middle)

    def points(self,region):
        return self.middle[region[tuple(np.floor(self.middle).astype(int).T)]]

    def residual(self,points):
        """Nearest segment rather than nearest sample. A missing segment cannot shorten the distance."""
        require(len(self.edges)>=6)
        ids = self.tree.query(points,k=6)[1]
        start = self.edges[ids,0]
        tangent = self.edges[ids,1]-start
        delta = points[:,None,:]-start
        param = (delta*tangent).sum(axis=2)/(tangent*tangent).sum(axis=2)
        error = delta-tangent*np.clip(param,0.,1.)[:,:,None]
        return error[np.arange(len(points)),(error*error).sum(axis=2).argmin(axis=1)]


def transform(points,centre,pose,reverse=False):
    delta,angle = np.array(pose[:2]),pose[2]
    c,s = np.cos(angle),np.sin(angle)
    rot = np.array([[c,-s],[s,c]])
    return (points-centre-delta)@rot+centre if reverse else (points-centre)@rot.T+centre+delta


def offsets(a,b,p,q,centre,pose):
    return np.concatenate((b.residual(transform(p,centre,pose)),
                           a.residual(transform(q,centre,pose,True))))


def estimate(a,b,zone,centre,radius,mode):
    p,q = a.points(zone),b.points(zone)
    if min(len(p),len(q))<12:
        return None
    def decode(x):
        return [float(x[0]),float(x[1]),float(x[2]/radius) if len(x)==3 else 0.]
    def error(x):
        return offsets(a,b,p,q,centre,decode(x)).ravel()
    fit = least_squares(error,np.zeros(2+int(mode=='rigid')),max_nfev=32,ftol=1.e-6,xtol=1.e-6)
    if not fit.success:
        return None
    singular = np.linalg.svd(fit.jac,compute_uv=False)
    return dict(pose=decode(fit.x),condition=float(singular[0]/max(singular[-1],1.e-12)),
                rms=float(np.sqrt(np.mean(fit.fun**2)*2.)))


def score(a,b,regions,scale,centre,fit):
    counts = [[len(f.points(r)) for r in regions] for f in (a,b)]
    shared = [k for j,k in enumerate(BINS) if min(v[j] for v in counts)>=.5*scale]
    record = dict(counts=counts,shared=shared,distances=None)
    if fit is None or len(shared)<3:
        return record
    zone = np.logical_or.reduce(regions)
    p,q = a.points(zone),b.points(zone)
    error = np.linalg.norm(offsets(a,b,p,q,centre,fit['pose']),axis=1)
    record['distances'] = dict(peak=float(error.max()),mean=float(error.mean()))
    return record


def evaluate(method,scale,pitch):
    require(list(method)==list(LEVELS) and scale>10. and .70<pitch<1.10)
    common = {name:set(BINS) for name in SIDES}
    tests = []
    for key,values in method.items():
        require(len(values)==2)
        for item in values:
            fit = item['registration']
            require(list(item['checks'])==list(SIDES))
            if fit is None:
                tests.append(False)
            else:
                pose = fit['pose']
                require(len(pose)==3 and np.isfinite(pose).all() and np.isfinite(fit['condition']))
                # Bound every point up to the envelope of the two ribbons.
                travel = np.linalg.norm(pose[:2])+8.*scale*abs(pose[2])
                tests.append(bool(fit['condition']<=100. and travel*pitch/scale<=.12))
            for name,report in item['checks'].items():
                sizes = report['counts']
                require(np.shape(sizes)==(2,len(BINS)) and min(map(min,sizes))>=0)
                ids = [k for j,k in enumerate(BINS) if min(v[j] for v in sizes)>=.5*scale]
                require(ids==report['shared'])
                common[name].intersection_update(ids)
                d = report['distances']
                require((d is not None)==(fit is not None and len(ids)>=3))
                if d:
                    require(0.<=d['mean']<=d['peak'])
                tests.append(bool(d and d['mean']<=.5 and d['peak']<=1.))
    for a,b in zip(*method.values(),strict=True):
        if a['registration'] and b['registration']:
            x,y = [np.asarray(t['registration']['pose']) for t in (a,b)]
            tests.append(bool(np.linalg.norm((x-y)[:2])+8.*scale*abs(x[2]-y[2])<=1.))
    return dict(stable=all(tests) and all(len(s)>=3 for s in common.values()),
                shared={k:sorted(s) for k,s in common.items()})


def observe(references,now,axes):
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
    pitch = surface.basis(axes)[2]
    centre = np.array(unmasked.shape,dtype=float)//2
    parts = {name:[(abs(sign*along-i)<.5)&(abs(cross)<2.5) for i in BINS]
             for name,sign in zip(SIDES,(-1.,1.),strict=True)}
    zone = np.logical_or.reduce([x for group in parts.values() for x in group])
    curves = {key:[Curve(segments(x,unmasked,pair)) for x in labels]
              for key,pair in zip(LEVELS,((0,2),(1,2)),strict=True)}
    out = {}
    for mode in MODES:
        data = {k:[] for k in LEVELS}
        for key,other in zip(LEVELS,LEVELS[::-1],strict=True):
            a,b = curves[key],curves[other]
            for i in range(2):
                fit = estimate(a[i],a[2],zone,centre,8.*scale,mode)
                checks = {name:score(b[i],b[2],tiles,scale,centre,fit) for name,tiles in parts.items()}
                data[key].append(dict(registration=fit,checks=checks))
        out[mode] = dict(levels=data,votes=evaluate(data,scale,pitch))
    return dict(images=ids,scale=scale,pitch=pitch,methods=out,authority=False)
