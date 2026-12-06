"""v5.2 final-step maximum-clearance proposal variant."""
import numpy as np
from scipy.optimize import minimize

from m6_hinge_feedback import pixel_jacobian
from m6_hinge_parallax_v5_1 import transport, _foreground, _edge_threat, proposal as baseline


def _tasks(f, obs, stored, cutter_q, ecm_q, rig, cfg):
    uv, depth = transport(f, stored, cutter_q)
    if not np.isfinite(uv).all() or np.any(uv<0) or np.any(uv>np.array(f.depth.shape[::-1])-1):
        raise ValueError('protected marker ray outside sensor')
    box = np.asarray(obs['bank_bounds'])
    points = np.vstack((uv, box))
    x, y = np.maximum(0, np.floor(points.min(0)-64).astype(int))
    X, Y = np.minimum(f.depth.shape[::-1], np.ceil(points.max(0)+65).astype(int))
    tasks = []
    angles = np.deg2rad(ecm_q[:2])
    trans = np.array([rig['transverse_x'],rig['transverse_y']])
    shaft = rig['axis_home']+np.tan(angles)@trans
    axes = np.cross(shaft,trans)/(shaft@shaft)/np.cos(angles)[:,None]**2
    jac = lambda pt,zz:pixel_jacobian(f,pt,zz,axes,rig['rcm_world'])
    for corners, dnear, truncated, pixels in _foreground(f.depth, obs['depth'], np.s_[y:Y,x:X]):
        center = corners.mean(0)
        # A contour clipped by the sensor cannot furnish an upper bound on its silhouette.
        if truncated:
            if _edge_threat(pixels, uv, box, cfg['clearance_px']):
                raise ValueError('truncated near contour at protected ray')
            continue
        radius = .5*max(corners[1]-corners[0])+cfg['clearance_px']
        near = jac(center,dnear)
        for pt,zz in zip(np.vstack((uv,np.clip(center,*box))), np.r_[depth,obs['depth']], strict=True):
            tasks.append((center-pt, near-jac(pt,zz), radius))
    return tasks


def _clearance(tasks, d):
    return min(np.linalg.norm(p+J@d)-r for p,J,r in tasks)


def _max_clearance(tasks, q, limit, radius, seed):
    lower = np.maximum(-limit-q, -radius)
    upper = np.minimum(limit-q, radius)
    bounds = list(zip(lower,upper))+[(None,None)]

    def slack(v):
        d,c = v[:2],v[2]
        return np.r_[[np.linalg.norm(p+J@d)-r-c for p,J,r in tasks],radius**2-d@d]

    def jac(v):
        d = v[:2]
        return np.array([np.r_[(p+J@d)@J/max(np.linalg.norm(p+J@d),1e-12),-1.] for p,J,r in tasks]+[np.r_[-2*d,0.]])

    starts = [seed,np.zeros(2)]
    for p,J,r in tasks:
        a = J.T@p
        if np.linalg.norm(p) <= 2*r and np.linalg.norm(a)>1e-6:
            a = radius*a/np.linalg.norm(a)
            b = np.array([-a[1],a[0]])
            starts.extend((a,-a,b,-b))
    best = np.asarray(seed).copy()
    for start in starts:
        d = np.clip(start,lower,upper)
        d *= min(1.,radius/max(np.linalg.norm(d),1e-12))
        fit = minimize(lambda v:-v[2], np.r_[d,_clearance(tasks,d)], jac=lambda v:[0.,0.,-1.],
                       method='SLSQP', bounds=bounds, constraints=[dict(type='ineq',fun=slack,jac=jac)],
                       options={'ftol':1e-9,'maxiter':100})
        if fit.success and min(slack(fit.x)) >= -1e-7:
            d = np.clip(fit.x[:2],lower,upper)
            d *= min(1.,radius/max(np.linalg.norm(d),1e-12))
            if _clearance(tasks,d)>_clearance(tasks,best):
                best = d
    return best


def last_step(f, obs, stored, cutter_q, ecm_q, rig, cfg):
    answer = baseline(f,obs,stored,cutter_q,ecm_q,rig,cfg,1)
    if answer is None:
        return None
    tasks = _tasks(f,obs,stored,cutter_q,ecm_q,rig,cfg)
    limit = np.array([rig['limits'][k] for k in ('yaw_deg','pitch_deg')])
    best = _max_clearance(tasks,ecm_q[:2],limit,cfg['max_step_deg'],answer[1])
    return best,_clearance(tasks,best)


def proposal(f, obs, stored, cutter_q, ecm_q, rig, cfg, remaining):
    if remaining != 1:
        return baseline(f,obs,stored,cutter_q,ecm_q,rig,cfg,remaining)
    result = last_step(f,obs,stored,cutter_q,ecm_q,rig,cfg)
    if result is None:
        return None
    d, _ = result
    return d,d
