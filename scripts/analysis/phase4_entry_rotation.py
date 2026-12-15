"""Offline camera-to-robot rotation from calibrated, aligned WORK images and encoders."""
import numpy as np

import phase4_optical_reach as reach
from phase4_optical_reach import array,check,orthogonal


def fit_rotation(aligned):
    """Axes are row vectors. Each rotation maps a camera column to a robot column."""
    check(len(aligned)==16,'incomplete yaw reference')
    estimates = [orthogonal(world).T@orthogonal(camera) for world,camera in aligned]
    u,s,vt = np.linalg.svd(np.mean(estimates,axis=0))
    check(s.min()>.99 and np.linalg.det(u@vt)>0.,'inconsistent hand-eye references')
    return orthogonal(u@vt)


def desired_axes(model,frame):
    """Convert a measured material frame to the calibrated offset hinge convention."""
    u,v,_ = orthogonal(frame)
    pivot = model.blade_local()[0][0]
    t = np.arctan2(pivot[0],-pivot[2])
    c,s = np.cos(t),np.sin(t)
    return c*v-s*u,-c*u-s*v


def solve(model,limits,plan,q,call,rotation):
    """No fixture origin, simulator transform, camera translation or slot identifier."""
    p,advance,delta = reach.visible(call)
    check(p==0 and not advance and plan['max_advance_mm'][0]==3,'wrong entry measurement')
    q = array(q,(6,))
    check(reach.in_limits(q,limits,plan['shaft_abs_max_deg']),'entry joint bounds')
    frame = orthogonal(call['observation']['chart']['axes'])@orthogonal(rotation).T
    z,x = desired_axes(model,frame)
    delta[1] -= plan['max_advance_mm'][0]
    check(delta[1]>0.,'nonforward entry')
    start = model.pose(q)[:,3]
    displacement = delta@frame
    target = start+.001*displacement
    result = reach.tool_pose.solve(model.pose,q,limits,target,z,x,yaw_col=0,
                                   tol_p=reach.POSITION_M,tol_axis=reach.ANGLE_RAD)
    solution = array(result['q'],(6,))
    pose = model.pose(solution)
    step = (pose[:,3]-start)*1000.
    ok = (result['converged'] and result['pos_err_m']<reach.POSITION_M
          and result['axis_err_rad']<reach.ANGLE_RAD and result['yaw_axis_err_rad']<reach.ANGLE_RAD
          and pose[:,0]@x>0. and pose[:,2]@z>0. and step@frame[1]>0.
          and reach.in_limits(solution,limits,plan['shaft_abs_max_deg']))
    return dict(ok=bool(ok),q=solution.tolist(),request_mm=displacement.tolist(),
                position_mm=float(result['pos_err_m']*1000.),iterations=result['iterations'],
                z_rad=result['axis_err_rad'],x_rad=result['yaw_axis_err_rad'])
