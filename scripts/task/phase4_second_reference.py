"""A previous optical observation can constrain depth but cannot supply a new cutting target."""
import numpy as np

from phase4_second_bisector import reading,geo,distance,check,confirm,stage,segment,clearance,kinematics
from phase4_second_approach import direction_error,digest


def reference(row,station):
    raw = row['call']['result']
    mark = raw['detail']['landmark']
    check(row['consumed'] is True and raw['observed'] is True and raw['bound'] and raw['state']=='near'
          and raw['jaw']=='closed' and row['steps']==177 and row['shutter']['serial']==8
          and row['stamp']==row['shutter']['stamp'] and raw['digest']==row['digest'] and digest(row['digest'])
          and raw['detail']['mode']=='measured' and mark['prefix']==0 and not mark['cross_checked']
          and np.allclose(row['jaws'],0.,atol=1.e-6,rtol=0.),'missing closed uncut reference')
    R,t = geo.orthogonal(station['cam_R']),geo.array(station['cam_t'],(3,))
    u,v = [R@geo.array(raw[k],(3,)) for k in ('u','v')]
    axes = geo.orthogonal([u,v,np.cross(u,v)])
    point = geo.array(mark['point_m'],(3,))
    check(np.allclose(point,geo.array(raw['tip_m'],(3,))+geo.array(mark['displacement_m'],(3,)),
                      atol=1.e-9,rtol=0.) and 0.<=raw['depth_check_mm']<=.25,'unbound measured datum')
    return dict(centre=R@point+t+.0001*v,axes=axes,digest=row['digest'],stamp=row['stamp'],
                sensor=row['shutter']['sensor'])


def constrain(ref,frame,row,station,model):
    R,t = geo.orthogonal(station['cam_R']),geo.array(station['cam_t'],(3,))
    item = reading(frame,row,R,t,model)
    u,v,n = ref['axes']
    check(row['stamp']>ref['stamp'] and row['digest']!=ref['digest'] and row['shutter']['sensor']==ref['sensor']
          and max(direction_error(item[k],a) for k,a in (('u',u),('v',v)))<=2.,'changed optical frame')
    raw = item['target']+.0001*item['v']
    delta = raw-ref['centre']
    correction = float(delta@n)
    check(.001<delta@v<.0025 and abs(delta@u)<=.0004 and abs(correction)<=.00015,'plane inconsistency')
    return dict(absolute=raw.tolist(),plane=(raw-correction*n).tolist(),correction_mm=correction*1000.,
                digest=row['digest'],reference=ref['digest'])


def projection(ref,frame,row,measurement,station,model,limits,protocol):
    check(protocol['max_advance_mm']==[3,2,2,2] and protocol['aim_before_diagonal_mm']==.10
          and frame['result']['chart']['state']=='near'
          and measurement==constrain(ref,frame,row,station,model),'unverified measurement')
    R,t = geo.orthogonal(station['cam_R']),geo.array(station['cam_t'],(3,))
    item = reading(frame,row,R,t,model)
    q = item['q']
    u,v,_ = ref['axes']
    centre = np.asarray(measurement['plane'])
    front = centre-.0015*item['pitch']*v
    check(distance(front,item['front'])<=.15,'inconsistent slit')
    angle = np.deg2rad(4.75)
    c,s = np.cos(angle),np.sin(angle)
    x,z = -c*u-s*v,c*v-s*u
    line = -np.column_stack((x,np.cross(z,x),z))@model.blade_local()[0][0]
    check(line@v>.009,'backward blade')
    shift = .0005*(4.5*item['pitch']-.10)*float(line@u)/float(line@v)
    target = centre-.0001*v+shift*u
    start,end,loss = segment(front,v,target,.002)
    check(loss==0.,'shortened aim')
    a = kinematics.solve(model,limits,q,start,x,z)
    b = kinematics.solve(model,limits,a,end,x,z)
    first,last = model.pose(a),model.pose(b)
    closed,travel = distance(first[:,3],model.pose(q)[:,3]),distance(last[:,3],first[:,3])
    arc = np.linspace(q,a,16)
    gap = min(clearance(model,model.pose(point),item['front'],item['v']) for point in arc)
    check(gap>=.4 and all(geo.in_limits(point,limits,3.) for point in arc)
          and 0.<=closed<=.4 and .2<=travel<=2. and (last[:,3]-first[:,3])@v>0.,'invalid stroke')
    for origin,lateral,along in ((front,u,v),(item['front'],item['u'],item['v'])):
        check(stage.geometry(model,first,origin,lateral,along)['ok'] and
              all(stage.alignment(model,p,origin,lateral,along)['admissible'] for p in (first,last)),
              'current or reference angle refused')
    return dict(start_q=a.tolist(),hypothetical_q=b.tolist(),travel_mm=travel,closed_mm=closed,
                clearance_mm=gap,loss_mm=loss,target_m=target.tolist(),shift_mm=1000.*shift,digest=row['digest'])


def pair(ref,proposal,frames,rows,measurements,station,model,limits,protocol):
    proof = confirm(proposal,frames,rows,station,model)
    plans = [projection(ref,f,r,m,station,model,limits,protocol)
             for f,r,m in zip(frames,rows,measurements,strict=True)]
    check(distance(*(np.asarray(p['target_m']) for p in plans))<=.05
          and distance(*(model.pose(np.asarray(p['start_q']))[:,3] for p in plans))<=.05,
          'unstable projection')
    return dict(proof=proof,projections=plans)
