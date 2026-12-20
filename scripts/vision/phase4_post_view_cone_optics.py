"""Frozen-ray parallax against the observed local foreground. No action or robot-state input."""
import numpy as np

from phase4_parallax_request import calibration,model
from phase4_material_transport import K,project,local,require,validate

FAR = .003
RADIUS = 32


def directions():
    """One legal outbound step, retaining the return. Express translations in the first camera."""
    rig,home = calibration()
    r,t = model.pose(model.HOME,rig,home)
    grid = list(model.grid(1))
    for q in grid:
        require(model.excursion(q)==[list(model.HOME),list(q),list(model.HOME)])
    rotation,centres = (np.array(v) for v in zip(*(model.pose(q,rig,home) for q in grid),strict=True))
    shifts = (centres-t)@r
    radius = abs(rig['rcm_distance_home']-model.HOME[2]+rig['insertion_home'])
    # Normalizing [1, tan(yaw), tan(pitch)] is non-expansive on this chart. Bound the tangent Jacobian.
    cap = radius*np.deg2rad(model.ANGLE)/np.cos(np.deg2rad(abs(model.BOUNDS).max()))**2
    require(len(grid)==72 and np.linalg.norm(shifts,axis=1).max()<=cap)
    return shifts,r.T@rotation,float(cap)


def shifted(q,z,front,centres):
    """Intersect each new line of sight with the old foreground plane, in the original pixel frame."""
    c = np.asarray(centres,float)
    require(q.shape==(2,) and np.isfinite(q).all() and c.ndim==2 and c.shape[1]==3 and np.isfinite(c).all()
            and np.isfinite([z,front]).all() and 0.<front<z and c[:,2].max()<front)
    point = np.r_[(K[2:]-q)/K[:2],1.]*z
    return project(c+(point-c)*((front-c[:,2])/(z-c[:,2]))[:,None])


def bound(q,z,front,cap):
    """Upper bound over all directions at the same pivot, also valid between sampled angles."""
    require(0.<=cap<front<z)
    tangent = np.linalg.norm((K[2:]-q)/K[:2])
    return float(K[:2].max()*cap*np.hypot(1.,tangent)*(z-front)/(front*(z-cap)))


def gap(q,centres):
    """Distance to a union of pixel cells. No interpolation across a depth edge."""
    require(centres.ndim==2 and centres.shape[1]==2 and len(centres)>0)
    return float(np.linalg.norm(np.maximum(abs(centres-q)-.5,0.),axis=1).min())


def inspect(frame,p,views):
    c,R,cap = views
    rgb,z,valid = frame
    q = project(p)
    x,y = np.rint(q).astype(int)
    r = RADIUS
    require(np.isfinite(p).all() and p[2]>0. and min(x,y,z.shape[1]-1-x,z.shape[0]-1-y)>r)
    area = np.s_[y-r:y+r+1,x-r:x+r+1]
    skin = local.face(rgb[area])&valid[area]&~local.metal(rgb[area])
    label = ('front' if skin[r,r] else 'metal' if local.metal(rgb[area])[r,r] else
             'wall' if local.wall(rgb[area])[r,r] else 'other')
    front = float(z[y,x])
    vv,uu = np.nonzero(skin)
    cells = np.column_stack((uu+x-r,vv+y-r))
    # Outside this window a possible front cell is at least r pixels away.
    dist = min(float(r),gap(q,cells)) if len(cells) else float(r)
    result = dict(uv=q.tolist(),label=label,depth=float(p[2]),front=front,gap=dist,possible=None,far=None)
    if label=='front' or not valid[y,x] or label not in ('metal','wall'):
        return result
    for name,delta in (('possible',0.),('far',FAR)):
        d = p[2]+delta
        if d<=front:
            continue
        pixels = shifted(q,d,front,c)
        maximum = float(np.linalg.norm(pixels-q,axis=1).max())
        limit = bound(q,d,front,cap)
        require(maximum<=limit+1.e-9 and limit<r)
        xyz = np.einsum('ij,ijk->ik',p*(d/p[2])-c,R)
        projected = project(xyz)
        inside = (xyz[:,2]>0.) & np.all((projected>=0.) & (projected<=np.array(z.shape[::-1])-1),axis=1)
        a,b = (np.rint(pixels).astype(int)-[x-r,y-r]).T
        ids = np.flatnonzero(inside&skin[b,a]).tolist()
        require(not ids or dist<=maximum+1.e-9)
        result[name] = dict(limit=limit,maximum=maximum,hits=ids,excluded=dist>limit+1.e-9)
    return result


def measure(image,anchors,rows,views):
    validate(image)
    require(len(rows) in (3,4) and rows==sorted(set(rows)) and set(rows)<=set(range(4,8)))
    require(len(anchors)==2 and all(a.shape==(4,2,3) for a in anchors))
    values = {key:[inspect(image,a[i-4,0],views) for i in rows]
              for key,a in zip(('loaded','arrival'),anchors,strict=True)}
    return dict(rows=rows,anchors=values,authority=False)
