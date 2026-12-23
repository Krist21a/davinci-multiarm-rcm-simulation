"""Evaluator-only CAD occlusion of a material point as the optical centre moves.

No robot commands or policy imports. A blocked segment excludes a ray. An open
segment does not prove visibility, correspondence, support, or motion clearance.
"""
from functools import lru_cache

import numpy as np

MODELS = ('420172','420093')
ARMS = ('psm1','psm3')
NEAR = .00001  # discard triangles within 10 microns of the queried endpoint


def check(ok,why):
    if not ok:
        raise ValueError(why)


@lru_cache(None)
def geometry(model):
    import instruments
    check(model in MODELS,'unexpected grasper')
    return instruments.geometry(model)


def local_mesh(model,angle):
    """Angle is the measured half-opening. Both jaw origins follow the ProGrasp slide."""
    from instruments import rpy_matrix
    g = geometry(model)
    check(np.isfinite(angle) and 0.<angle<.1,'not a closed support observation')
    hinge = g['hinge_Y']+np.array([0.,2.*angle*g['hinge_slope_m_per_rad'],0.])
    parts = []
    for direction,k in ((1,'jaw_plus'),(-1,'jaw_minus')):
        v,f = g[k]
        x = (v@rpy_matrix(0.,0.,direction*angle).T+hinge-g['tip_Y'])@g['T_Y_tip'][:3,:3]
        parts.append(x[f])
    return np.asarray(parts)


def check_contacts(tri,contacts):
    """Compare with the independently logged upper and lower CAD intersections in TCP."""
    x = np.array([r['local_xyz'] for r in contacts])
    check(len(x)>=2 and x.shape==(len(contacts),3) and np.isfinite(x).all(),'missing contacts')
    errors = []
    for faces,key in zip(tri,('upper','lower'),strict=True):
        a,b,c = faces.transpose(1,0,2)
        u,v = b-a,c-a
        det = u[:,0]*v[:,2]-u[:,2]*v[:,0]
        valid = abs(det)>1.e-16
        inv = np.divide(1.,det,out=np.zeros_like(det),where=valid)
        dx,dz = (x[:,None]-a)[:,:,[0,2]].transpose(2,0,1)
        r,s = (dx*v[:,2]-dz*v[:,0])*inv,(dz*u[:,0]-dx*u[:,2])*inv
        hit = valid&(r>=-1.e-9)&(s>=-1.e-9)&(r+s<=1.+1.e-9)
        check(hit.any(1).all(),'unmatched gripper contact')
        h = a[:,1]+r*u[:,1]+s*v[:,1]
        z = np.where(hit,h,np.inf).min(1) if key=='upper' else np.where(hit,h,-np.inf).max(1)
        errors.extend(abs(z-[p[key] for p in contacts]))
    return float(1000.*max(errors))


def poses(tcp,parts):
    check(tcp.shape==(2,3,4) and np.isfinite(tcp).all(),'missing gripper matrices')
    out = []
    for q,tri in zip(tcp,parts,strict=True):
        R = q[:,:3]
        check(np.allclose(R.T@R,np.eye(3),atol=1.e-6,rtol=0.) and np.linalg.det(R)>0.,'invalid tool rotation')
        out.append(tri.reshape(-1,3,3)@R.T+q[:,3])
    return out


def first_hit(tri,origin,ray):
    """Nearest positive ray parameter for a two-sided triangle mesh."""
    a,b,c = tri.transpose(1,0,2)
    u,v = b-a,c-a
    p = np.cross(ray,v)
    det = np.sum(u*p,axis=1)
    valid = abs(det)>1.e-17
    inv = np.divide(1.,det,out=np.zeros_like(det),where=valid)
    w = origin-a
    s = np.sum(w*p,axis=1)*inv
    q = np.cross(w,u)
    r = (q@ray)*inv
    depth = np.sum(q*v,axis=1)*inv
    hit = valid&(s>=0.)&(r>=0.)&(s+r<=1.)&(depth>0.)
    return float(depth[hit].min()) if hit.any() else None


def surfaces(nodes,tcp,contacts,axis,layer):
    """Mirror the two rendered faces of the full-thickness tabs, including compression."""
    check(nodes.shape==(14,24,3) and abs(np.linalg.norm(axis)-1.)<1.e-7 and 0.<layer<.001,
          'bad material or normal')
    h = np.broadcast_to(axis*layer*.5,nodes.shape).copy()
    recorded = set()
    for arm,q in zip(ARMS,tcp,strict=True):
        for r in contacts[arm]:
            j = r['node']
            span = r['upper']-r['lower']
            check(0<=j<nodes.size//3 and j not in recorded and 0.<span<layer,
                  'invalid contact assignment')
            recorded.add(j)
            h.reshape(-1,3)[j] = q[:,1]*(span*.5)
    return nodes+h,nodes-h


def cone(tri,point,centre,cap,origins):
    """Project blockers along rays *from* the fixed target onto its unit tangent chart.

    Only triangles strictly in front of the target and closer than every
    optical centre in the bounding ball contribute. A disk fully inside the
    union blocks every centre in the ball, including unsampled directions.
    Dropping triangles crossing either clipping plane can only lose exclusions.
    """
    import shapely
    delta = centre-point
    length = np.linalg.norm(delta)
    check(tri.ndim==3 and tri.shape[1:]==(3,3) and origins.ndim==2 and origins.shape[1]==3
          and np.isfinite(tri).all() and np.isfinite(origins).all() and 0.<cap<length/2.
          and np.max(np.linalg.norm(origins-centre,axis=1))<=cap+1.e-10,'invalid centre envelope')
    z = delta/length
    x = np.cross(z,np.eye(3)[np.argmin(abs(z))])
    x /= np.linalg.norm(x)
    y = np.cross(z,x)
    basis = np.column_stack((x,y,z))
    pts = (tri-point)@basis
    use = (pts[:,:,2]>NEAR).all(1)&(pts[:,:,2]<length-cap-NEAR).all(1)
    pts = pts[use]
    bound = cap/np.sqrt(length**2-cap**2)
    uv = pts[:,:,:2]/pts[:,:,2:]
    # Discard only triangles whose projected bounding box misses the entire cone.
    box = bound*1.1
    uv = uv[np.all((uv.min(1)<=box)&(uv.max(1)>=-box),axis=1)]
    rays = (origins-point)@basis
    xy = rays[:,:2]/rays[:,2:]
    check(np.linalg.norm(xy,axis=1).max()<=bound+1.e-10,'direction outside bound')
    if not len(uv):
        return dict(excluded=False,blocked=0,margin_mm=None)
    polygons = shapely.polygons(uv)
    union = shapely.union_all(polygons[shapely.is_valid(polygons)])
    if union.is_empty:
        return dict(excluded=False,blocked=0,margin_mm=None)
    check(union.is_valid,'invalid angular union')
    mid = shapely.Point(0.,0.)
    dist = float(union.boundary.distance(mid)) if union.covers(mid) else -float(union.distance(mid))
    # Convert angular slope to a centre displacement, clipping the reported
    # certificate at cap. This is not a minimum required robot translation.
    margin = float(1000.*min(cap,length*dist/np.hypot(1.,dist)))
    hit = shapely.intersects_xy(union,xy[:,0],xy[:,1])
    excluded = bool(dist>bound+1.e-9)
    check(not excluded or hit.all(),'sample contradicts exclusion')
    return dict(excluded=excluded,blocked=sum(1<<int(i) for i in np.flatnonzero(hit)),
                margin_mm=margin)
