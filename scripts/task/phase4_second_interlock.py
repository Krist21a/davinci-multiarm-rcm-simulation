"""Independent geometric veto. No second opening or advance is authorized by this module."""
import numpy as np

import phase4_second_reference as reference
from phase4_second_reference import geo,distance,check,reading,segment,kinematics,clearance,stage,confirm
from phase4_second_approach import direction_error


def orientation(ref,origin,model,start,end):
    u,v = ref['axes'][:2]
    initial = stage.geometry(model,start,origin,u,v)
    views = [stage.alignment(model,p,origin,u,v) for p in (start,end)]
    return dict(start=initial,angles=views,
                ok=bool(initial['ok'] and all(x['admissible'] for x in views)))


def measured(ref,frame,row,station,model,limits,protocol):
    R,t = geo.orthogonal(station['cam_R']),geo.array(station['cam_t'],(3,))
    item = reading(frame,row,R,t,model)
    q,u,v = item['q'],item['u'],item['v']
    check(row['stamp']>ref['stamp'] and row['digest']!=ref['digest']
          and row['shutter']['sensor']==ref['sensor'] and row['consumed'] is True
          and protocol['max_advance_mm']==[3,2,2,2] and protocol['aim_before_diagonal_mm']==.10
          and frame['result']['chart']['state']=='near' and geo.in_limits(q,limits,3.)
          and max(direction_error(a,b) for a,b in zip((u,v),ref['axes'][:2],strict=True))<=2.,
          'missing or inconsistent local optics')
    front = item['front']
    angle = np.deg2rad(4.75)
    c,s = np.cos(angle),np.sin(angle)
    x,z = -c*u-s*v,c*v-s*u
    line = -np.column_stack((x,np.cross(z,x),z))@model.blade_local()[0][0]
    check(line@v>.009,'backward blade')
    shift = .0005*(4.5*item['pitch']-.10)*float(line@u)/float(line@v)
    # The earlier view never changes the new target, tip, pitch, orientation or setback.
    goal = item['target']+shift*u
    start,end,loss = segment(front,v,goal,.002)
    check(loss==0.,'shortened aim')
    a = kinematics.solve(model,limits,q,start,x,z)
    b = kinematics.solve(model,limits,a,end,x,z)
    first,last = model.pose(a),model.pose(b)
    closed,travel = distance(first[:,3],model.pose(q)[:,3]),distance(last[:,3],first[:,3])
    arc = np.linspace(q,a,16)
    gap = min(clearance(model,model.pose(point),front,v) for point in arc)
    check(gap>=.4 and all(geo.in_limits(point,limits,3.) for point in arc)
          and 0.<=closed<=.4 and .2<=travel<=2. and (last[:,3]-first[:,3])@v>0.,
          'invalid adjustment')
    current = orientation(dict(axes=[u,v]),front,model,first,last)
    initial = orientation(ref,front,model,first,last)
    return dict(start_q=a.tolist(),hypothetical_q=b.tolist(),travel_mm=travel,closed_mm=closed,
                clearance_mm=gap,loss_mm=loss,target_m=goal.tolist(),shift_mm=1000.*shift,digest=row['digest'],
                current=current,reference=initial)


def proposal(uncut,plan,frames,rows,station,model,limits,protocol):
    ref = reference.reference(uncut,station)
    proof = confirm(plan,frames,rows,station,model)
    check([r['steps'] for r in rows]==[264,265] and [r['shutter']['serial'] for r in rows]==[13,14],
          'out-of-sequence near reads')
    items = [measured(ref,f,r,station,model,limits,protocol) for f,r in zip(frames,rows,strict=True)]
    target = distance(*(np.asarray(p['target_m']) for p in items))
    origin = distance(*(model.pose(np.asarray(p['start_q']))[:,3] for p in items))
    check(target<=.05 and origin<=.05,'unstable candidates')
    return dict(proof=proof,projections=items,target_repeat_mm=target,start_repeat_mm=origin,
                reference=ref['digest'],accepted=all(v[k]['ok'] for v in items for k in ('current','reference')))


def closed_adjustment(record):
    check(record['accepted'] is True and len(record['projections'])==2
          and record['proof']['digests']==[v['digest'] for v in record['projections']]
          and len(set(record['proof']['digests']+[record['reference']]))==3
          and 0.<=record['start_repeat_mm']<=.05 and 0.<=record['target_repeat_mm']<=.05
          and all(v['current']['ok'] and v['reference']['ok'] and .2<=v['travel_mm']<=2.
                  and v['clearance_mm']>=.4 and 0.<=v['closed_mm']<=.4 and v['loss_mm']==0.
                  for v in record['projections']),'closed adjustment refused')
    return geo.array(record['projections'][-1]['start_q'],(6,)).copy()
