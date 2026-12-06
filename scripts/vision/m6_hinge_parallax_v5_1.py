"""v5.1 read-only proposal with sensor-edge pixel threat extraction."""
import numpy as np
from scipy import ndimage
from scipy.optimize import minimize

from m6_hinge_feedback import pixel_jacobian

KEYS = ('distal_uv','proximal_uv','third_uv')


def reference(f, marker, q):
    if not marker['valid']:
        return None
    points = []
    for key in KEYS:
        uv = np.asarray(marker[key])
        x, y = np.rint(uv).astype(int)
        if not (1 <= x < f.depth.shape[1]-1 and 1 <= y < f.depth.shape[0]-1):
            return None
        z = float(np.median(f.depth[y-1:y+2,x-1:x+2]))
        if not 0 < z < f.far*.999:
            return None
        p = np.r_[(np.array(f.depth.shape[::-1])/2-uv-.5)*z/f.focal, z]
        points.append(f.R@p+f.t)
    return np.asarray(points), np.asarray(q).copy()


def transport(f, stored, q):
    if stored is None or not np.allclose(stored[1], q, atol=1e-6, rtol=0):
        raise ValueError('marker reference invalid after cutter motion')
    pc = (stored[0]-f.t)@f.R
    if np.any(pc[:,2] <= 0):
        raise ValueError('transported rays behind camera')
    return np.array(f.depth.shape[::-1])/2-.5-f.focal*pc[:,:2]/pc[:,2,None], pc[:,2]


def _foreground(depth, z_ref, roi):
    """Use the ROI to discover foreground; measure each whole connected component."""
    blobs, _ = ndimage.label((depth>0)&(depth<.55*z_ref))
    ids = sorted(set(np.unique(blobs[roi]))-{0})
    if not ids:
        return
    boxes = ndimage.find_objects(blobs)
    H, W = depth.shape
    for i in ids:
        yy, xx = boxes[i-1]
        mask = blobs[yy,xx] == i
        if mask.sum() < 8:
            continue
        corners = np.array([[xx.start,yy.start],[xx.stop-1,yy.stop-1]])
        truncated = min(xx.start, yy.start) == 0 or xx.stop == W or yy.stop == H
        yield corners, float(np.median(depth[yy,xx][mask])), truncated, np.argwhere(mask)[:,::-1]+corners[0] if truncated else None

def _edge_threat(pixels, uv, box, pad):
    if np.any(np.linalg.norm(pixels[:,None,:]-uv, axis=2) <= pad):
        return True
    nearest = np.clip(pixels, *box)
    return bool(np.any(np.linalg.norm(pixels-nearest, axis=1) <= pad))

def proposal(f, obs, stored, cutter_q, ecm_q, rig, cfg, remaining):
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
    if not tasks or all(np.linalg.norm(p)>=radius for p,_,radius in tasks):
        return None
    radius = remaining*cfg['max_step_deg']
    if radius <= 0:
        raise ValueError('no view travel remaining')
    limit = np.array([rig['limits'][k] for k in ('yaw_deg','pitch_deg')])
    bounds = list(zip(np.maximum(-limit-ecm_q[:2],-radius),np.minimum(limit-ecm_q[:2],radius)))
    def slack(d):
        return np.array([((p+J@d)@(p+J@d))/r**2-1. for p,J,r in tasks]+[1.-d@d/radius**2])
    def slope(d):
        return np.vstack([2*(p+J@d)@J/r**2 for p,J,r in tasks]+[-2*d/radius**2])
    # Numerical starts are directions of measured separation gradients, not poses
    # sent to the simulator. Opposite and tangent starts handle a centered blocker.
    starts = [np.zeros(2)]
    for p,J,r in tasks:
        if np.linalg.norm(p) <= 2*r:
            a = J.T@p
            if np.linalg.norm(a)>1e-6:
                a *= radius/np.linalg.norm(a)
                b = np.array([-a[1],a[0]])
                starts.extend([a,-a,b,-b])
    best = None
    for start in starts:
        result = minimize(lambda d:d@d,np.clip(start,*np.array(bounds).T),jac=lambda d:2*d,
                          bounds=bounds, constraints=[dict(type='ineq',fun=slack,jac=slope)],method='SLSQP',
                          options={'ftol':1e-9,'maxiter':80})
        if result.success and min(slack(result.x)) >= -1e-7 and (best is None or result.fun < best@best):
            best = result.x
    if best is None:
        raise ValueError('no predicted optical clearance within remaining guarded travel')
    return best, best*min(1.,cfg['max_step_deg']/np.linalg.norm(best))
