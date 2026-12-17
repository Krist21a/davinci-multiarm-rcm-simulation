"""Single fixed orientation for both poses. No pose feedback from the simulator."""
import numpy as np

from phase4_second_start import stage,segment,kinematics,reading,geo,distance,confirm,check,clearance


def measure(frame,row,station,model):
    R,t = geo.orthogonal(station['cam_R']),geo.array(station['cam_t'],(3,))
    item = reading(frame,row,R,t,model)
    centre = item['target']+.0001*item['v']
    tip = model.pose(item['q'])[:,3]
    relative = tip+(centre-item['tip'])
    check(distance(centre,relative)<=.4,'tool and camera disagree')
    return dict(absolute=centre.tolist(),relative=relative.tolist(),digest=row['digest'])


def from_exposure(frame,row,station,model,limits,protocol):
    R,t = geo.orthogonal(station['cam_R']),geo.array(station['cam_t'],(3,))
    item = reading(frame,row,R,t,model)
    p = frame['result']['landmark']['prefix']
    check(p==3 and frame['result']['chart']['state']=='near' and protocol['max_advance_mm']==[3,2,2,2]
          and protocol['aim_before_diagonal_mm']==.10,'unexpected second exposure')
    q,u,v = item['q'],item['u'],item['v']
    tip = model.pose(q)[:,3]
    front = tip+(item['front']-item['tip'])
    aim = tip+(item['target']-item['tip'])
    x,z = stage.orientation(model,u,v)
    line = -np.column_stack((x,np.cross(z,x),z))@model.blade_local()[0][0]
    check(.009<line@v and (aim-tip)@v>.0002,'backward blade')
    arm = .0005*((p+1.5)*item['pitch']-protocol['aim_before_diagonal_mm'])
    shift = arm*float(line@u)/float(line@v)
    start,end,loss = segment(front,v,aim+shift*u,.001*protocol['max_advance_mm'][1])
    check(loss==0.,'shortened aim')
    start_q = kinematics.solve(model,limits,q,start,x,z)
    end_q = kinematics.solve(model,limits,start_q,end,x,z)
    first,last = model.pose(start_q),model.pose(end_q)
    closed = distance(first[:,3],tip)
    projected = distance(last[:,3],first[:,3])
    arc = np.linspace(q,start_q,16)
    gap = min(clearance(model,model.pose(a),front,v) for a in arc)
    check(closed<=.4 and gap>=.4 and all(geo.in_limits(a,limits,3.) for a in arc)
          and stage.geometry(model,first,front,u,v)['ok'] and stage.alignment(model,first,front,u,v)['admissible']
          and stage.alignment(model,last,front,u,v)['admissible']
          and .2<=projected<=2. and (last[:,3]-first[:,3])@v>0.,'unverified adjustment')
    return dict(start_q=start_q.tolist(),hypothetical_q=end_q.tolist(),travel_mm=projected,
                closed_mm=closed,clearance_mm=gap,target_m=(aim+shift*u).tolist(),loss_mm=loss,
                shift_mm=1000.*shift,digest=row['digest'])


def project(proposal,frames,rows,station,model,limits,protocol):
    proof = confirm(proposal,frames,rows,station,model)
    items = [from_exposure(f,r,station,model,limits,protocol) for f,r in zip(frames,rows,strict=True)]
    a,b = items
    target = distance(np.array(a['target_m']),np.array(b['target_m']))
    start = distance(*(model.pose(np.asarray(i['start_q']))[:,3] for i in items))
    check(target<=.05 and start<=.05,'disagreement at adjusted start or target')
    return dict(proof=proof,repeat_mm=target,start_repeat_mm=start,projections=items)
