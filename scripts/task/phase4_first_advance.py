"""A single first advance in a disposable simulation. No gripper or controller access."""
import numpy as np

import phase4_first_stage as stage
import phase4_first_open as gate
from phase4_first_open import bind,geo,check
from phase4_near_sequence import clearance,distance,direction_error


def propose(row,last,ticket,station,model,limits,veto):
    """Require a live intact reference and a fresh, post-opening chart before spending it."""
    old = last['decision']
    result = gate.inspect(row,ticket,old['entrance'],model,station)
    obs = row['call']['result']
    surface = obs.get('entrance')
    check(veto.phase=='advance' and veto.last.token==(0,4) and veto.last.status=='UNCUT'
          and veto.last.prefix==veto.last.closures==0 and set(ticket['review'])==veto.seen
          and last['digest']==ticket['exposures'][-1] and last['stamp']==ticket['stamp']
          and row['shutter']['sensor']==last['shutter']['sensor'] and row['q']==last['q']
          and gate.valid(result,row['call']['ms']),'missing opening or reference')
    check(surface and surface['uncut_hypothesis'] is True and obs['failed_at'] is None
          and 0.<=surface['depth_check_mm']<=.25 and .15<surface['half_mm']<.45
          and surface['samples']>=500 and surface['wall']['samples']>=48
          and 10.5<surface['length_mm']<12.,'missing fresh entrance')
    R,t = geo.orthogonal(station['cam_R']),geo.array(station['cam_t'],(3,))
    q = geo.array(row['q'],(6,))
    check(geo.in_limits(q,limits,3.),'encoder margin')
    pose = model.pose(q)
    axes = geo.orthogonal(surface['axes'])
    u,v,_ = axes@R.T
    far = geo.array(obs['edge_m'],(3,))
    local = geo.array(surface['local_mm'],(3,))
    centre = geo.array(surface['point_m'],(3,))
    check(np.linalg.norm(far+.001*(local@axes)-centre)<1.e-9,'incoherent surface')
    front = R@geo.array(surface['front_m'],(3,))+t
    tip = geo.array(result['tip'],(3,))
    pitch = float((R@far+t-front)@v)/13.
    check(.0007<pitch<.0011 and abs(13000.*pitch-surface['length_mm'])<1.e-6
          and distance(front,old['row0'])<=.40 and distance(tip,front-.001*v)<=.40
          and max(direction_error(a,np.asarray(old[k])) for a,k in [(u,'u'),(v,'v')])<=2.,
          'changed frame')
    x,z = stage.orientation(model,u,v)
    line = -np.column_stack((x,np.cross(z,x),z))@model.blade_local()[0][0]
    check(line@v>.009,'invalid blade geometry')
    goal = R@centre+t+.5*(2.5*pitch-.0001)*float(line@u)/float(line@v)*u
    delta = distance(goal,old['projection']['target_m'])
    check(delta<=.05,'target drift')
    image = pose.copy()
    image[:,3] = tip
    limit = front+10.*pitch*v
    rooms = []
    for p in (pose,image):
        check(stage.geometry(model,p,front,u,v)['ok'] and stage.alignment(model,p,front,u,v)['admissible'],
              'entry alignment')
        rooms.append(bind.fsm.sweep_room(model.blade_local(),p[:,3],p[:,2],p[:,0],v,limit))
    allowed = veto.advance_amount(0.,tip,v,goal,min(rooms))
    offset = goal-pose[:,3]
    length = float(np.linalg.norm(offset))
    cap = min(allowed,float(offset@v))
    check(.0002<=cap<=.003,'invalid reach')
    loss = max(0.,length-(cap-2.*geo.POSITION_M))
    check(loss<=.00015,'shortening exceeded')
    end = goal-loss*offset/length
    end_q = stage.kinematics.solve(model,limits,q,end,x,z)
    terminal = model.pose(end_q)
    travel = distance(terminal[:,3],pose[:,3])
    margin = clearance(model,terminal,goal+(.5*pitch+.0001)*v,v)-.30
    check(.20<=travel<=1000.*cap and (terminal[:,3]-pose[:,3])@v>0.
          and (terminal[:,3]-goal)@v<geo.POSITION_M and margin>0.
          and stage.alignment(model,terminal,front,u,v)['admissible']
          and geo.in_limits(end_q,limits,3.),'invalid terminal pose')
    projection = dict(start_q=q.tolist(),hypothetical_q=end_q.tolist(),target_m=goal.tolist(),
                      closed_mm=0.,travel_mm=travel,loss_mm=loss*1000.)
    return dict(result,projection=projection,change_mm=delta,pitch_mm=pitch*1000.,row0=front.tolist(),
                u=u.tolist(),v=v.tolist(),cap_mm=cap*1000.,room_mm=min(rooms)*1000.,margin_mm=margin)
