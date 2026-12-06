"""Optical support and working-view errors. No simulator, event or scorer inputs."""
import numpy as np
from scipy import ndimage

from m5_v3_perception_v11 import _observe, inks


def features(f, marker, rows):
    sides = _observe(f.rgb, f.depth, focal=f.focal, far=f.far, sigma=0., prefix_mm=0, goal_mm=9)
    spans = {}
    if sides is not None:
        (left, right), ctx = sides
        label = ctx[0]
        for j in rows:
            if j in left and j in right:
                length = float(np.linalg.norm(right[j] - left[j]))
                if .0065 <= length <= .0115:
                    spans[j] = length
    else:
        label = inks(f.rgb)
    valid = np.isfinite(f.depth) & (f.depth > 0) & (f.depth < .999*f.far)
    bank = valid & (label >= 0) & np.isin(label % 13, rows)
    v, u = np.nonzero(bank)
    if len(v) < 8:
        raise ValueError('no terminal chart direction for view feedback')
    center = np.array([np.median(u), np.median(v)])
    uv = [marker[k+'_uv'] for k in ('distal', 'proximal', 'third') if marker[k+'_uv'] is not None]
    points = np.array([[min(u), min(v)], [max(u), max(v)], *uv])
    lo, hi = points.min(0), points.max(0)
    z = float(np.median(f.depth[bank]))
    # Only an observed near surface local to the task can supply a parallax direction.
    h, w = f.depth.shape
    x, y = np.maximum(np.floor(lo-64).astype(int), 0)
    X, Y = np.minimum(np.ceil(hi+65).astype(int), [w, h])
    crop = np.s_[y:Y, x:X]
    near = valid[crop] & (f.depth[crop] < .55*z)
    blobs, _ = ndimage.label(near)
    objects = []
    for i, box in enumerate(ndimage.find_objects(blobs), 1):
        yy, xx = box
        mask = blobs[box] == i
        if mask.sum() >= 8:
            objects.append(([x+xx.start, y+yy.start], [x+xx.stop-1, y+yy.stop-1],
                            float(np.median(f.depth[crop][box][mask]))))
    return dict(spans=spans, center=center, bounds=[lo, hi], bank_bounds=[[min(u), min(v)], [max(u), max(v)]],
                depth=z, objects=objects,
                marker_ok=bool(marker['valid']), marker_count=len(uv), shape=[w, h])


def deficit(reference, current, cfg):
    paired = sorted(reference.keys() & current.keys())
    if len(paired) < cfg['min_pairs']:
        raise ValueError('insufficient matched optical tension stations')
    errors = np.array([reference[j]-current[j] for j in paired])
    error = float(np.median(errors))
    if not np.isfinite(errors).all() or np.median(abs(errors-error)) > cfg['max_mad_m']:
        raise ValueError('inconsistent optical tension stations')
    if error < -cfg['deadband_m']:
        raise ValueError('optical span above loaded band')
    return error


def pull_step(error, travel, cfg):
    if not np.isfinite([error, travel]).all() or not 0 <= travel <= cfg['travel_per_arm_m']:
        raise ValueError('invalid traction state')
    if abs(error) <= cfg['deadband_m']:
        return 0.
    step = min(cfg['kp']*error, cfg['max_step_m'], cfg['travel_per_arm_m']-travel)
    if step <= 1e-9:
        raise ValueError('traction travel exhausted or negative request')
    return step


def view_error(obs, anchor, cfg):
    """Desired pixel displacement; a foreground displacement is relative to the work ROI."""
    lo, hi = obs['bounds']
    pad = cfg['clearance_px']
    nearby, threats = False, []
    for a, b, z in obs['objects']:
        a, b = np.asarray(a), np.asarray(b)
        # Minimum translation separating the two measured rectangles.
        distance = np.r_[hi+pad-a, b-(lo-pad)]
        nearby |= distance.min() >= -3*pad
        if distance.min() >= 0:
            k = int(np.argmin(distance))
            desired = np.zeros(2)
            desired[k % 2] = (1 if k < 2 else -1)*(distance[k]+1)
            threats.append((distance[k], desired, (a+b)/2, z))
    if threats:
        _, desired, center, z = max(threats, key=lambda t:t[0])
        return 'parallax', desired, center, z
    if not obs['marker_ok']:
        raise ValueError('marker unavailable without a directed optical correction')
    pad = cfg['edge_margin_px']
    edge = np.maximum(0., pad-lo) - np.maximum(0., hi+pad+1-obs['shape'])
    if np.any(edge):
        return 'edge', edge, obs['center'], obs['depth']
    diff = anchor-obs['center']
    if not nearby and np.linalg.norm(diff) > cfg['tracking_deadband_px']:
        return 'tracking', diff, obs['center'], obs['depth']
    return None


def pixel_jacobian(f, uv, z, axes, pivot):
    """d(pixel)/d(degree), for a stationary measured point and rotation about the RCM."""
    pp = np.array(f.depth.shape[::-1])/2
    p = np.r_[(pp-uv-.5)*z/f.focal, z]
    dp = -f.R.T @ np.cross(axes, f.R@p+f.t-pivot).T
    return -np.deg2rad(1.)*f.focal*(dp[:2]-p[:2, None]*dp[2]/z)/z


def camera_step(f, obs, request, q, rig, cfg):
    mode, desired, uv, depth = request
    transverse = np.array([rig['transverse_x'], rig['transverse_y']])
    angles = np.deg2rad(q[:2])
    shaft = rig['axis_home'] + np.tan(angles) @ transverse
    axes = np.cross(shaft, transverse)/(shaft@shaft)/np.cos(angles)[:, None]**2
    J = pixel_jacobian(f, uv, depth, axes, rig['rcm_world'])
    if mode == 'parallax':
        J -= pixel_jacobian(f, obs['center'], obs['depth'], axes, rig['rcm_world'])
    if not np.isfinite(J).all() or np.linalg.cond(J) > 20:
        raise ValueError('ill-conditioned ECM optical Jacobian')
    delta = np.linalg.solve(J, desired)
    return delta*min(1., cfg['max_step_deg']/max(np.linalg.norm(delta), 1e-12))
