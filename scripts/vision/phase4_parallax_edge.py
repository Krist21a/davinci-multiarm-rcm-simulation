"""Apparent right obstruction in an optical chart. No robot or material state."""
import numpy as np
from scipy.spatial.transform import Rotation

from phase4_transverse_observer import require

SIZE = (1280,960)
F = 640./np.tan(np.deg2rad(35.))
PP = (np.asarray(SIZE)-1.)*.5
LEVELS = (3.,4.,5.,6.)
X = np.linspace(0.,14.,561)
D = np.arange(-1,2)
HOME = (3.,0.,.08)
ANGLE = 1.25
BOUNDS = np.array([[-2.,4.5],[-1.5,4.5]])


def pose(q,rig,home):
    """Fixed pivot, oblique optical axis. Only calibrated camera parameters are needed."""
    require(np.shape(q)==(3,) and np.isfinite(q).all() and rig['constrain_roll'])
    limits = rig['limits']
    require(abs(q[0])<=limits['yaw_deg'] and abs(q[1])<=limits['pitch_deg']
            and limits['insertion_min']<=q[2]<=limits['insertion_max'])
    basis = np.array([rig[t] for t in ('axis_home','transverse_x','transverse_y')])
    require(basis.shape==(3,3) and np.allclose(basis@basis.T,np.eye(3),atol=1.e-7,rtol=0.))
    a = basis[0]
    b = a+np.tan(np.deg2rad(q[:2]))@basis[1:]
    b /= np.linalg.norm(b)
    R = Rotation.align_vectors(b,a)[0].as_matrix()@home
    t = rig['rcm_world']-b*(rig['rcm_distance_home']-q[2]+rig['insertion_home'])
    require(R.shape==(3,3) and np.allclose(R.T@R,np.eye(3),atol=1.e-7,rtol=0.)
            and np.linalg.det(R)>0. and np.isfinite(t).all())
    return R,t


def legal(q):
    return bool(np.shape(q)==(3,) and np.isfinite(q).all() and q[2]==HOME[2]
                and (q[:2]>=BOUNDS[:,0]).all() and (q[:2]<=BOUNDS[:,1]).all())


def excursion(target):
    """Budget includes return. The farthest reachable sampled point is one step from home."""
    require(legal(target) and 0.<np.linalg.norm(np.subtract(target[:2],HOME[:2]))<=ANGLE+1.e-9)
    return [list(HOME),list(target),list(HOME)]


def grid(n):
    """Include every in-box outer radius and angular limit intersection on a polar grid."""
    require(n in (1,3))
    directions = np.deg2rad(np.arange(0.,360.,5.))
    base = np.array(HOME[:2])
    for vec in np.column_stack([np.cos(directions),np.sin(directions)]):
        caps = np.where(vec>0.,BOUNDS[:,1]-base,BOUNDS[:,0]-base)
        cap = np.min(np.divide(caps,vec,out=np.full(2,np.inf),where=abs(vec)>1.e-12))
        point = np.clip(base+vec*min(n*ANGLE,cap),*BOUNDS.T)
        q = [*point.tolist(),HOME[2]]
        require(legal(q) and np.linalg.norm(point-base)<=n*ANGLE+1.e-9)
        yield q


def lines(front,u,v):
    base = np.asarray([front,u,v],float)
    require(base.shape==(3,3) and np.isfinite(base).all() and .01<base[0,2]<.3
            and np.allclose(base[1:]@base[1:].T,np.eye(2),atol=1.e-6,rtol=0.))
    return base[0]+.001*(X[None,:,None]*base[1]+np.asarray(LEVELS)[:,None,None]*base[2])


def project(xyz):
    require(np.isfinite(xyz).all() and (xyz[...,2]>.002).all())
    return PP-F*xyz[...,:2]/xyz[...,2:]


def medians(z,points):
    """Native 3x3 range consensus. No interpolation across a missing depth."""
    require(z.shape==SIZE[::-1] and z.dtype==np.float32)
    uv = np.rint(project(points)).astype(int)
    require((uv>=1).all() and (uv<np.asarray(SIZE)-1).all())
    x,y = uv[...,0],uv[...,1]
    window = z[y[...,None,None]+D[:,None],x[...,None,None]+D].reshape(x.shape+(9,))
    valid = np.isfinite(window)&(window>0.)
    return np.where(valid.sum(axis=-1)>=5,np.sort(np.where(valid,window,np.inf),axis=-1)[...,4],np.nan)


def crossings(z,points,target_z):
    """Follow only foreground connected to the outer edge of the search interval."""
    depths = medians(z,points)
    available = np.isfinite(depths)
    near = available & (depths<target_z-.005)
    rows = []
    for depth,mask,good in zip(depths,near,available,strict=True):
        last = np.flatnonzero(~mask)
        if not len(last):
            return None
        cut = int(last[-1])+1
        if cut<16 or cut+16>len(X) or not good[cut-16:cut+16].all() or mask[cut-16:cut].any():
            return None
        rows.append([float(.5*(X[cut-1]+X[cut])),float(np.median(depth[cut:cut+16]))])
    return rows


def measure(z,chart):
    return crossings(z,chart,chart[:,:,2])


def predict(z,chart,reference,offset):
    """Intersect each candidate ray with the optically measured foreground plane per level."""
    require(np.shape(reference)==(len(LEVELS),2) and np.isfinite(reference).all())
    c = np.asarray(offset,float)
    require(c.shape==(3,) and np.isfinite(c).all())
    front = np.array(reference)[:,1,None,None]
    alpha = (front-c[2])/(chart[:,:,2:]-c[2])
    require(np.all((0.<alpha)&(alpha<1.)))
    return crossings(z,c+alpha*(chart-c),chart[:,:,2])


def edges(rows):
    return None if rows is None else [r[0] for r in rows]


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


def ranked(proposals):
    """Maximize the minimum predicted exposure across the four independent transects."""
    base = np.array(proposals['initial'])
    candidates = []
    for i,row in enumerate(proposals['readings']):
        if row['edge'] is not None:
            change = np.asarray(row['edge'])-base
            candidates.append((float(change.min()),float(np.median(change)),-i))
    if not candidates:
        return None
    worst,median,index = max(candidates)
    return dict(index=-index,worst_mm=worst,median_mm=median)
