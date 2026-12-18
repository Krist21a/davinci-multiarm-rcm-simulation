"""Screen one joint optical basis before any third closed move, retaining all six vetoes."""
from unittest.mock import patch

import numpy as np

import phase4_approach_live as live
import phase4_bisector as bisector
from phase4_next_stroke import stage,clearance,geo,distance,orientation
from phase4_common_frame import current,check,ORIGINAL


def joint(uncut,frames,rows,station,model,limits,protocol,settings):
    ref = current.adjustment.reference.reference(uncut,station)
    a,b = current.path.pair(frames,rows,station,model,'near')
    check(a['prefix']==b['prefix']==5 and ref['stamp']<rows[0]['stamp']
          and ref['sensor']==rows[0]['shutter']['sensor']
          and ref['digest'] not in (a['digest'],b['digest']),'wrong third reference')
    views = (a,b,dict(u=ref['axes'][0],v=ref['axes'][1]))
    u,v,_ = current.control.consensus(views)
    tip = model.pose(b['q'])[:,3]
    relative = {k:tip+.5*((a[k]-a['tip'])+(b[k]-b['tip'])) for k in ('target','front')}
    centre = dict(b,**relative,tip=tip,u=u,v=v,pitch=.5*(a['pitch']+b['pitch']))
    candidate = current.PROJECT(centre,model,limits,protocol,settings)
    start,end = [np.asarray(candidate[k]) for k in ('start_q','hypothetical_q')]
    current.path.common_start((a,b),model,limits,start,.40)
    initial,terminal = model.pose(start),model.pose(end)
    tests = [current.adjustment.orientation(dict(axes=[o['u'],o['v']]),z['front'],model,initial,terminal)
             for o in views for z in (a,b)]
    check(all(t['ok'] for t in tests),'no shared direction at third joint estimate')
    worst = max(angle['hinge_deg'] for t in tests for angle in t['angles'])
    return dict(candidate,basis='joint',maximum_hinge_deg=worst,
                sources=[ref['digest'],a['digest'],b['digest']])


def proposal(*args):
    try:
        return ORIGINAL(*args)
    except ValueError as exc:
        if str(exc)!='no feasible shared blade direction':
            raise
    return joint(*args)


def near(d,n,*args):
    check(n==2,'only the third placement')
    with patch.object(current,'proposal',proposal):
        return live.near(d,n,*args)


def projection(o,model,limits,protocol,settings):
    p,u,v,q = (o[k] for k in ('prefix','u','v','q'))
    check(p==5 and protocol['max_advance_mm']==[3,2,2,2]
          and protocol['aim_before_diagonal_mm']==.10 and settings[str(p)]==[4.75,.30],
          'unexpected progression or stroke settings')
    tip = model.pose(q)[:,3]
    front = tip+(o['front']-o['tip'])
    aim = tip+(o['target']-o['tip'])
    x,z = bisector.orientation(model,u,v)
    line = -np.column_stack((x,np.cross(z,x),z))@model.blade_local()[0][0]
    check(.009<line@v and (aim-tip)@v>.0002,'backward stroke')
    arm = .0005*((p+1.5)*o['pitch']-.10)
    shift = arm*float(line@u)/float(line@v)
    start,end,loss = stage.segment(front,v,aim+shift*u,.002)
    check(loss==0.,'shortened stroke')
    a = stage.kinematics.solve(model,limits,q,start,x,z)
    b = stage.kinematics.solve(model,limits,a,end,x,z)
    first,last = model.pose(a),model.pose(b)
    travel = distance(first[:,3],last[:,3])
    arc = np.linspace(q,a,16)
    gap = min(clearance(model,model.pose(j),front,v) for j in arc)
    closed = distance(first[:,3],tip)
    check(closed<=.40 and gap>=.40 and .20<=travel<=2. and (last[:,3]-first[:,3])@v>0.
          and all(geo.in_limits(j,limits,3.) for j in (*arc,*np.linspace(a,b,16)))
          and orientation(dict(axes=[u,v]),front,model,first,last)['ok'],'invalid planned motion')
    return dict(start_q=a.tolist(),hypothetical_q=b.tolist(),travel_mm=travel,closed_mm=closed,
                clearance_mm=gap,target_m=(aim+shift*u).tolist(),loss_mm=loss,
                shift_mm=1000.*shift,digest=o['digest'],bisector=True)


def physical(*args):
    try:
        return proposal(*args)
    except ValueError as exc:
        if str(exc)!='no shared direction at third joint estimate':
            raise
    with patch.object(current,'PROJECT',projection):
        return joint(*args)


def alternative(d,n,*args):
    check(n==2,'only the third placement')
    with patch.object(current,'proposal',physical):
        return live.near(d,n,*args)
