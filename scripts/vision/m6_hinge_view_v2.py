"""Constrained image-based ECM steering. Recalled pixel offsets can only direct a new exposure."""
import numpy as np
from scipy.optimize import minimize

import m6_hinge_feedback as v1


def project_disk(J, desired, q, limits, radius):
    """Bounded least squares in the intersection of angular headroom and the rate disk."""
    lower = np.maximum(-limits-q, -radius)
    upper = np.minimum(limits-q, radius)
    if np.any(lower > 0) or np.any(upper < 0):
        raise ValueError('ECM already outside angular envelope')
    unconstrained = np.linalg.solve(J, desired)
    start = np.clip(unconstrained, lower, upper)
    start *= min(1., radius/max(np.linalg.norm(start), 1e-12))
    # Normalize the pixel objective to avoid SLSQP line-search scale sensitivity.
    scale = max(1., desired@desired)
    fit = minimize(lambda d: np.sum((J@d-desired)**2)/scale, start,
                   jac=lambda d: 2*J.T@(J@d-desired)/scale, bounds=list(zip(lower, upper)),
                   constraints=[dict(type='ineq', fun=lambda d:radius**2-d@d, jac=lambda d:-2*d)],
                   method='SLSQP', options={'ftol':1e-10})
    if not fit.success:
        raise ValueError('no converged bounded ECM solution')
    step = np.clip(fit.x, lower, upper)
    return step*min(1., radius/max(np.linalg.norm(step), 1e-12))


def steer(f, obs, marker, offsets, anchor, q, rig, cfg):
    if offsets is None and not marker['valid']:
        raise ValueError('no current or initialized marker direction')
    pts = []
    for i, key in enumerate(('distal_uv', 'proximal_uv', 'third_uv')):
        uv = marker[key]
        pts.append(obs['center']+offsets[i] if uv is None else np.asarray(uv))
    pts = np.asarray(pts)
    if marker['valid']:
        offsets = pts-obs['center']
    limits = np.array([rig['limits'][k] for k in ('yaw_deg', 'pitch_deg')])
    angles = np.deg2rad(q[:2])
    trans = np.array([rig['transverse_x'], rig['transverse_y']])
    shaft = rig['axis_home'] + np.tan(angles)@trans
    axes = np.cross(shaft, trans)/(shaft@shaft)/np.cos(angles)[:, None]**2
    jac = lambda uv,z: v1.pixel_jacobian(f, uv, z, axes, rig['rcm_world'])
    bg = jac(obs['center'], obs['depth'])
    pad = cfg['clearance_px']
    threats = []
    for a, b, z in obs['objects']:
        a, b = np.array(a), np.array(b)
        center = (a+b)/2
        radius = max(b-a)/2+pad
        # Protect the entire terminal print, not just its centroid.
        chart_point = np.clip(center, *obs['bank_bounds'])
        targets = np.vstack((pts, chart_point))
        dist = np.linalg.norm(center-targets, axis=1)
        if np.min(dist) < radius:
            threats.append((radius-np.min(dist), center, z, radius, targets))
    if threats:
        _, center, z, radius, targets = max(threats, key=lambda t:t[0])
        J = jac(center,z)-bg
        if not np.isfinite(J).all() or np.linalg.cond(J) > 20:
            raise ValueError('unobservable foreground parallax')
        # The gradient points away from all threatened rays. If exactly centered,
        # use the direction away from the currently visible terminal bank.
        vectors = center-targets
        lengths = np.linalg.norm(vectors, axis=1)
        away = np.sum(vectors/np.maximum(lengths[:,None],1.)*np.maximum(0.,radius-lengths)[:,None], axis=0)
        if np.linalg.norm(away) < 1.:
            away = center-obs['center']
        if np.linalg.norm(away) < 1.:
            raise ValueError('foreground has no directed optical escape')
        direction = away/np.linalg.norm(away)
        along = vectors@direction
        disc = radius**2-np.sum(vectors*vectors,axis=1)+along**2
        distance = max((-a+np.sqrt(d) for a,d in zip(along,disc) if d >= 0), default=0.)
        mode, desired = 'parallax', direction*(1.+distance)
    else:
        request = v1.view_error(dict(obs, objects=[]), anchor, cfg)
        if request is None:
            return None, offsets
        mode, desired, _, _ = request
        J = bg
    if not np.isfinite(J).all() or np.linalg.cond(J) > 20:
        raise ValueError('unobservable ECM correction')
    delta = project_disk(J, desired, q[:2], limits, cfg['max_step_deg'])
    if np.linalg.norm(desired)-np.linalg.norm(desired-J@delta) < 1.:
        raise ValueError('insufficient legal ECM headroom for pixel error')
    return (mode, desired, delta), offsets
