"""Only a fresh camera observation and the matching advance may propose a first bite."""
from copy import deepcopy

import numpy as np

import phase4_first_advance as path
from phase4_first_advance import check,geo,stage,distance,direction_error,bind,clearance


def evaluate(initial,row,opened,station,model,review):
    basic = initial(row,opened,station,model,review)
    obs = row['call']['result']
    surface = obs.get('entrance')
    check(obs.get('arrival') is True and surface and surface['uncut_hypothesis'] is True
          and obs['failed_at'] is None and obs['profiles']['station']['valid'] is True
          and not obs['profiles']['original']['valid']
          and 0.<=surface['depth_check_mm']<=.25 and .15<surface['half_mm']<.45
          and surface['samples']>=800 and 200<=surface['shadow']<=600
          and 10.5<surface['length_mm']<12.,'missing current surface')
    wall = surface['wall']
    fits = geo.array(wall['fits_px'],(2,))
    check(24<=wall['hidden_columns']<=32 and np.ptp(fits)<=1.5
          and np.ptp(geo.array(wall['side_depth_m'],(3,)))<=.00035
          and wall['samples']>=144 and 0.<=wall['scatter_mm']<1.2 and 8<=wall['span_px']<=18
          and abs(wall['level_px']-fits.mean())<1.e-9 and abs(wall['level_px']-wall['tangent_px'])<=2.,
          'surface disagreement')
    R,t = geo.orthogonal(station['cam_R']),geo.array(station['cam_t'],(3,))
    axes = geo.orthogonal(surface['axes'])
    u,v,_ = axes@R.T
    far = geo.array(obs['edge_m'],(3,))
    local = geo.array(surface['local_mm'],(3,))
    centre = geo.array(surface['point_m'],(3,))
    check(np.linalg.norm(far+.001*(local@axes)-centre)<1.e-9,'changed optical surface')
    front = R@geo.array(surface['front_m'],(3,))+t
    pitch = float((R@far+t-front)@v)/13.
    plan = opened['decision']
    drift = distance(front,plan['row0'])
    check(.0007<pitch<.0011 and abs(13000.*pitch-surface['length_mm'])<1.e-6 and drift<=.40
          and max(direction_error(a,np.asarray(plan[k])) for a,k in [(u,'u'),(v,'v')])<=2.,
          'inconsistent current frame')
    x,z = stage.orientation(model,u,v)
    line = -np.column_stack((x,np.cross(z,x),z))@model.blade_local()[0][0]
    check(line@v>.009,'invalid blade')
    goal = R@centre+t+.5*(2.5*pitch-.0001)*float(line@u)/float(line@v)*u
    change = distance(goal,plan['projection']['target_m'])
    check(change<.05,'first target moved')
    fk = model.pose(geo.array(row['q'],(6,)))
    optical = fk.copy()
    optical[:,3] = geo.array(basic['tip'],(3,))
    checks = {}
    for name,pose in (('encoder',fk),('image',optical)):
        tip = pose[:,3]
        alignment = stage.alignment(model,pose,front,u,v)
        margin = clearance(model,pose,goal+(.5*pitch+.0001)*v,v)-.30
        room = bind.fsm.sweep_room(model.blade_local(),tip,pose[:,2],pose[:,0],v,front+10.*pitch*v)
        gap = distance(tip,goal)
        check(alignment['admissible'] and np.linalg.norm(np.cross(front-tip,v))<=.0015
              and abs(pose[:,2]@u)<=np.sin(np.deg2rad(5.)) and room>=0. and margin>0.
              and 0.<(goal-tip)@v<=.00015 and gap<=.15,'unconfirmed closure clearance')
        checks[name] = dict(alignment=alignment,margin_mm=margin,room_mm=room*1000.,gap_mm=gap)
    return dict(basic,target_m=goal.tolist(),front_m=front.tolist(),u=u.tolist(),v=v.tolist(),
                pitch_mm=pitch*1000.,change_mm=change,drift_mm=drift,checks=checks)


class Permit:
    """One use. Rejected or stale readbacks burn the permit before any command."""
    def __init__(self,row):
        self.bound = deepcopy(row)
        self.used = False

    def spend(self,row,stamp,steps,serial,sensor,q,jaws):
        fresh,self.used = not self.used,True
        check(fresh and row==self.bound and row['consumed'] is True and 0.<row['ms']<=200.
              and row['stamp']==stamp==row['shutter']['stamp'] and steps==row['steps']==195
              and serial==row['shutter']['serial']==10 and sensor==row['shutter']['sensor']
              and row['digest']==row['call']['result']['digest'] and bind.digest(row['digest'])
              and row['call']['result']['arrival'] is True and row['decision']['change_mm']<.05
              and np.array_equal(q,row['q']) and np.array_equal(jaws,row['jaws'])
              and np.allclose(jaws,.5,atol=1.e-6,rtol=0.),'expired closure proposal')
        return dict(digest=row['digest'],stamp=stamp,steps=steps,serial=serial,sensor=sensor,q=list(row['q']))
