"""Offline kinematic projection from one aligned closed view. No simulator interface."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
from m5_v3_rigid_fk_v2 import CutterFK
import tool_pose

POSITION_M = 1.e-6
ANGLE_RAD = .0001


def check(ok,why):
    if not ok:
        raise ValueError(why)


def array(x,shape):
    result = np.asarray(x,dtype=float)
    check(result.shape==shape and np.isfinite(result).all(),'invalid measurement')
    return result


def orthogonal(x):
    a = array(x,(3,3))
    check(np.linalg.det(a)>0. and np.allclose(a@a.T,np.eye(3),atol=1.e-6,rtol=0.),
          'invalid basis')
    return a


def aligned_basis(model,pose):
    """Invert the aligned fixture convention. This assumption requires an independent audit."""
    pivot = model.blade_local()[0][0]
    angle = np.arctan2(pivot[0],-pivot[2])
    c,s = np.cos(angle),np.sin(angle)
    x,_,z = orthogonal(pose[:,:3]).T
    u,v = -c*x-s*z,-s*x+c*z
    return orthogonal([u,v,np.cross(u,v)])


def visible(call):
    check(call['bound'] is True and call['late'] is False and 0<=call['reader_ms']<=call['ms']<=200.
          and type(call['agreement']) is bool,'unavailable closed view')
    obs = call['observation']
    check(obs['bound'] is True and obs['jaw']=='closed' and obs['mode']=='measured'
          and obs['digest'] and obs['landmark'] is not None and obs['chart'] is not None,'no measurement')
    mark = obs['landmark']
    p = mark['prefix']
    check(type(p) is int and p in (0,3,5,7) and mark['cross_checked'] is False,'invalid position')
    tip = array(obs['tip_m'],(3,))
    delta = array(mark['displacement_m'],(3,))
    check(np.allclose(tip,array(obs['chart']['tip_m'],(3,)),atol=1.e-10,rtol=0.)
          and np.allclose(tip+delta,array(mark['point_m'],(3,)),atol=1.e-10,rtol=0.),'different anchors')
    return p,call['agreement'],orthogonal(obs['chart']['axes'])@delta*1000.


def in_limits(q,limits,shaft):
    return bool(np.all(q>limits[0]) and np.all(q<limits[1]) and max(abs(q[:2]))<=shaft)


def project(model,limits,plan,q,measurement):
    """Inputs are the current joint reading, current optical vector and fixed parameters."""
    q = array(q,(6,))
    p,advance,delta = measurement
    check(type(p) is int and p in (0,3,5,7) and type(advance) is bool,'bad stage')
    delta = array(delta,(3,)).copy()
    check(in_limits(q,limits,plan['shaft_abs_max_deg']),'invalid input joints')
    maximum = plan['max_advance_mm'][(0,3,5,7).index(p)]
    initial = model.pose(q)
    frame = aligned_basis(model,initial)
    if not advance:
        delta[1] -= maximum
    length = float(np.linalg.norm(delta))
    check(delta[1]>0. and length>0.,'nonforward estimate')
    maximum_request = maximum-1000.*POSITION_M
    limited = advance and length>maximum_request
    if limited:
        delta *= maximum_request/length
    target = initial[:,3]+.001*(delta@frame)
    result = tool_pose.solve(model.pose,q,limits,target,initial[:,2],initial[:,0],
                             yaw_col=0,tol_p=POSITION_M,tol_axis=ANGLE_RAD)
    solution = array(result['q'],(6,))
    pose = model.pose(solution)
    actual = 1000.*(pose[:,3]-initial[:,3])
    travelled = float(np.linalg.norm(actual))
    ok = (result['converged'] and result['pos_err_m']<POSITION_M and result['axis_err_rad']<ANGLE_RAD
          and result['yaw_axis_err_rad']<ANGLE_RAD and pose[:,0]@initial[:,0]>0.
          and in_limits(solution,limits,plan['shaft_abs_max_deg']) and actual@frame[1]>0.
          and (not advance or travelled<=maximum))
    return dict(prefix=p,advance=advance,delta_mm=delta.tolist(),unclipped_mm=length,
                limited=limited,travel_mm=travelled,q=solution.tolist(),ok=bool(ok),
                iterations=result['iterations'],position_mm=1000.*result['pos_err_m'],
                z_rad=result['axis_err_rad'],x_rad=result['yaw_axis_err_rad'],at_limit=result['at_limit'])
