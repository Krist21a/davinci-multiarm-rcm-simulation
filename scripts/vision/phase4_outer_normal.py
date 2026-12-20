"""Estimate small material displacements over the same visible surface in two native depth maps."""
from functools import partial
from unittest.mock import patch

import numpy as np

import phase4_matched_outer as matched
from phase4_outer_registration import fit,local,K,project,ray,require,RADII

MODES = ('transverse','transverse_depth')


def normal_flow(a,b,centre,radius,axis,mode):
    """Robust first-order normal flow. Each direction uses its own destination surface normals."""
    require(mode in MODES and radius in fit.RADII)
    if a is None or b is None:
        return None
    u = np.asarray(axis,float)
    require(u.shape==(3,) and np.isfinite(u).all() and abs(np.linalg.norm(u)-1.)<1.e-6
            and np.array_equal(a['origin'],b['origin']))
    basis = u[:,None] if mode==MODES[0] else np.column_stack((u,[0.,0.,1.]))
    offset = np.asarray(centre)-a['origin']
    rows = []
    for src,dst in zip(a['planes'],b['planes'],strict=True):
        # No front-to-wall transitions, filled pixels or tool boundaries.
        mask = src[2]&dst[2]
        y,x = np.indices(mask.shape)
        mask &= (x-offset[0])**2+(y-offset[1])**2<=radius**2
        delta = dst[3][mask]-src[3][mask]
        keep = abs(delta[:,2])<=.75
        n = dst[4][mask][keep]
        rows.append(np.column_stack((n@basis,np.sum(n*delta[keep],axis=1))))
    data = np.concatenate(rows)
    if len(data)<12 or not np.isfinite(data).all():
        return None
    jac,target = data[:,:-1],data[:,-1]
    q = np.zeros(basis.shape[1])
    for _ in range(12):
        residual = target-jac@q
        weights = 1./(1.+(residual/.10)**2)
        normal = (jac.T*weights)@jac/len(jac)
        eig = np.linalg.eigvalsh(normal)
        if eig[-1]<1.e-8 or eig[0]<1.e-4*eig[-1]:
            return None
        step = np.linalg.solve(normal,jac.T@(weights*residual)/len(jac))
        q += step
        if np.linalg.norm(basis@q)>.75:
            return None
        if np.linalg.norm(basis@step)<.0005:
            break
    return dict(mm=(basis@q).tolist(),condition=float(eig[0]/eig[-1]),support=[len(r) for r in rows],
                residual_mm=float(np.median(abs(target-jac@q))))


def transfer(previous,now,xyz,radius,mode,axis):
    require(mode in MODES and radius in RADII)
    if xyz[2]<=0.:
        return None
    r = fit.RADII[RADII.index(radius)]
    p = project(xyz)
    first = normal_flow(fit.patch(previous,p),fit.patch(now,p),p,r,axis,mode)
    if first is None:
        return None
    q = project(xyz+.001*np.array(first['mm']))
    other = local.lift(now[:2],q,K)
    if other is None:
        return None
    second = normal_flow(fit.patch(now,q),fit.patch(previous,q),q,r,axis,mode)
    if second is None:
        return None
    cycle = float(np.linalg.norm(np.add(first['mm'],second['mm'])))
    returned = other+.001*np.array(second['mm'])
    err = float(np.linalg.norm(ray(xyz)-ray(returned)))
    if cycle>.12 or err>1.:
        return None
    centre = p+.5*((q-p)-(project(returned)-q))
    point = local.lift(now[:2],centre,K)
    if point is None:
        return None
    return dict(mode=mode,radius=r,first=first,second=second,cycle_mm=cycle,cycle_px=err,xyz=point.tolist())


def register(loaded,refs,now,observed,axis,near,mode):
    with patch.object(matched.base,'transfer',partial(transfer,mode=mode,axis=axis)):
        return matched.register(loaded,refs,now,observed,axis,near)
