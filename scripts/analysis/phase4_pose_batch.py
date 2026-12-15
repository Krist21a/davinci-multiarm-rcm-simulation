"""Batched central differences for the calibrated closed tool. No live arm or command path."""
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

import phase4_optical_reach as optics
from m5_v3_rigid_fk import shaft_basis

reference = optics.tool_pose


def rotations(axis, angles):
    vectors = np.zeros((len(angles),3))
    vectors[:,axis] = angles
    return Rotation.from_rotvec(vectors).as_matrix()


def probes(model, coordinates):
    """Twelve FK evaluations, in the same plus/minus order as the original solver."""
    q = optics.array(coordinates,(12,6))
    # Only the first two joints affect the shaft frame. Avoid recompiling that frame
    # for each of the eight insertion/wrist perturbations.
    cache = {}
    for point in q:
        key = tuple(point[:2])
        if key not in cache:
            cache[key] = (shaft_basis(model.basis,point),
                          float(model.twist_rad @ np.r_[1.,point[:2]]))
    bases, twists = zip(*(cache[tuple(p[:2])] for p in q))
    bases = np.stack(bases)
    pitch = bases @ rotations(0,np.asarray(twists)+q[:,3]) @ rotations(2,q[:,4])
    yaw = pitch @ model.pitch_to_yaw[:3,:3] @ rotations(2,q[:,5])
    pos = model.rcm+(model.insertion_intercept+q[:,2,None])*bases[:,:,0]
    pos += (pitch @ model.pitch_to_yaw[:3,3,None])[:,:,0]
    pos += (yaw @ model.tip_Y[:,None])[:,:,0]
    return yaw @ model.tip_R, pos


def batch_jacobian(poses, target, z, x):
    axes, positions = poses
    side = axes[:,:,0]
    sign = np.where((side @ x) >= 0.,1.,-1.)
    loss = np.column_stack((positions-target, .02*np.cross(axes[:,:,2],z),
                            .02*np.cross(side,sign[:,None]*x)))
    return ((loss[:6]-loss[6:])/(2*reference._FD_EPS[:,None])).T.copy()


def for_frame(model):
    """One private cache per exposure. Different targets still get different residuals."""
    scale = reference._SCALE
    delta = np.diag(reference._FD_EPS)

    @lru_cache(maxsize=10)
    def derivatives(values):
        coord = np.asarray(values)
        return probes(model,np.vstack((coord+delta,coord-delta))/scale)

    def solve(fk,q0,limits,target_p,target_axis,target_yaw_axis,*,yaw_col,tol_p,tol_axis):
        optics.check(type(model) is optics.CutterFK and fk == model.pose and yaw_col == 0
                     and tol_p == optics.POSITION_M and tol_axis == optics.ANGLE_RAD,
                     'unregistered solver inputs')
        lo = optics.array(limits[0],(6,)) + reference._MARGIN
        hi = optics.array(limits[1],(6,)) - reference._MARGIN
        goal = optics.array(target_p,(3,))
        z = optics.array(target_axis,(3,))
        x = optics.array(target_yaw_axis,(3,))
        optics.check(min(np.linalg.norm(z),np.linalg.norm(x)) > 0.,'invalid requested direction')
        z,x = z/np.linalg.norm(z),x/np.linalg.norm(x)

        def residual(q):
            return reference._residual(fk(q),goal,z,x,1.,.02,2,0)

        q = np.clip(optics.array(q0,(6,)),lo,hi)
        coords = q*scale
        lower,upper = lo*scale,hi*scale
        error,position,axial,lateral = residual(q)
        for used in range(1,31):
            jac = batch_jacobian(derivatives(tuple(coords)),goal,z,x)
            normal = jac.T @ jac + reference._DAMPING**2*np.eye(6)
            try:
                change = np.linalg.solve(normal, jac.T @ error)
            except np.linalg.LinAlgError:
                break
            step = np.clip(change,-reference._STEP_MAX,reference._STEP_MAX)
            coords = np.clip(coords-step,lower,upper)
            q = coords/scale
            error,position,axial,lateral = residual(q)
            if position < tol_p and max(axial,lateral) < tol_axis:
                break
        at_limit = [name for i,name in enumerate(reference.Q_NAMES)
                    if q[i] <= lo[i]+1.e-9 or q[i] >= hi[i]-1.e-9]
        return dict(q=q,pos_err_m=position,axis_err_rad=axial,yaw_axis_err_rad=lateral,
                    iterations=used,converged=bool(position < tol_p and max(axial,lateral) < tol_axis),
                    at_limit=at_limit)
    return solve
