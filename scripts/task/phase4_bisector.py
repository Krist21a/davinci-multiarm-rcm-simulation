"""Closed-only bisector trial. No command for entering the sheet, changing aperture or cutting."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import phase4_near_sequence as previous
from phase4_near_sequence import geo,check,geometry,ORDER,STEPS,stage
import phase3_guarded_stop as optical


def orientation(model,u,v):
    geo.orthogonal([u,v,np.cross(u,v)])
    pivot = model.blade_local()[0][0]
    angle = .5*np.arctan2(pivot[0],-pivot[2])
    s,c = np.sin(angle),np.cos(angle)
    return -c*u-s*v,c*v-s*u


def alignment(model,pose,front,u,v):
    """Use the original optical guard with an unprinted, already registered world chart."""
    geo.orthogonal(pose[:,:3])
    geo.orthogonal([u,v,np.cross(u,v)])
    chart = SimpleNamespace(direction=v,opening=-u,front=front)
    return optical.alignment(pose,model.blade_local()[0][0],chart,np.eye(3),np.zeros(3))


def approach(model,limits,q,front,u,v):
    x,z = orientation(model,u,v)
    goal = front-.001*v
    r = geo.tool_pose.solve(model.pose,q,limits,goal,z,x,yaw_col=0,
                            tol_p=geo.POSITION_M,tol_axis=geo.ANGLE_RAD)
    point = geo.array(r['q'],(6,))
    pose = model.pose(point)
    check(r['converged'] and geo.in_limits(point,limits,3.) and not np.allclose(q,point,rtol=0.,atol=1.e-6)
          and np.linalg.norm(pose[:,3]-goal)<geo.POSITION_M and r['pos_err_m']<geo.POSITION_M
          and max(r['axis_err_rad'],r['yaw_axis_err_rad'],np.linalg.norm(pose[:,0]-x),
                  np.linalg.norm(pose[:,2]-z))<geo.ANGLE_RAD,'bisector IK refused')
    info = geometry(model,pose,front,u,v)
    info['alignment'] = alignment(model,pose,front,u,v)
    check(info['ok'] and info['alignment']['admissible'],'invalid bisector pose')
    return point,info


class Sequence(previous.Sequence):
    def observe(self,tag,stamp,q,digest,call):
        try:
            # Dedicated single loop. Only replace the solve at the second 5 mm observation.
            if tag=='confirm':
                with patch.object(previous,'approach',approach):
                    result = super().observe(tag,stamp,q,digest,call)
            else:
                result = super().observe(tag,stamp,q,digest,call)
            row = call['result']
            old = geo.array(row['chord'],(2,3))
            geo.orthogonal([*old,np.cross(*old)])
            result['disagreement_deg'] = [stage.direction_error(self.base.R@axis,np.array(result[k]))
                                          for axis,k in zip(old,('u','v'),strict=True)]
            check(max(result['disagreement_deg'])<=2. and 0.<=row['depth_check_mm']<=.25
                  and .15<row['half_mm']<.45,'inconsistent edge witness')
            if tag in ('near','verify'):
                model = self.base.model
                pose = model.pose(q)
                image = pose.copy()
                image[:,3] = result['tip']
                p,u,v = (np.asarray(result[k]) for k in ('row0','u','v'))
                for key,part in (('fk_angles',pose),('image_angles',image)):
                    angles = alignment(model,part,p,u,v)
                    check(angles['admissible'],'closed optical angle mismatch')
                    result[key] = angles
            return result
        except Exception:
            self.pending = self.base.pending = None
            self.stopped = self.base.stopped = True
            raise
