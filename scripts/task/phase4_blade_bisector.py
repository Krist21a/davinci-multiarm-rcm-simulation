"""Optical blade bisector when no measured 4.75-degree heading fits all three observations."""
from unittest.mock import patch

import numpy as np

import phase4_bisector as bisector
import phase4_blade_span as previous
from phase4_blade_span import baseline,live,check,geo,path,adjustment,distance

MODES = ('original','entry_split','entry_restage')
COMMON = baseline.common.balanced


def project(view,model,limits,protocol,settings):
    check(view['prefix']==7 and protocol['max_advance_mm']==[3,2,2,2]
          and protocol['aim_before_diagonal_mm']==.10 and settings['7']==[4.75,.25],
          'unexpected terminal settings')
    q,u,v = (view[k] for k in ('q','u','v'))
    x,z = bisector.orientation(model,u,v)
    tip = model.pose(q)[:,3]
    front = tip+(view['front']-view['tip'])
    aim = tip+(view['target']-view['tip'])
    line = -np.column_stack((x,np.cross(z,x),z))@model.blade_local()[0][0]
    check(line@v>.009 and (aim-tip)@v>.0002,'backward proposal')
    shift = .25*.009*float(line@u)/float(line@v)
    start,end,loss = path.stage.segment(front,v,aim+shift*u,.002)
    check(loss==0.,'shortened terminal aim')
    a = path.stage.kinematics.solve(model,limits,q,start,x,z)
    b = path.stage.kinematics.solve(model,limits,a,end,x,z)
    first,last = model.pose(a),model.pose(b)
    closed = distance(first[:,3],tip)
    travel = distance(first[:,3],last[:,3])
    arc = np.linspace(q,a,16)
    gap = min(path.clearance(model,model.pose(j),front,v) for j in arc)
    check(closed<=.40 and gap>=.40 and .20<=travel<=2. and (last[:,3]-first[:,3])@v>0.
          and all(geo.in_limits(j,limits,3.) for j in (*arc,*np.linspace(a,b,16)))
          and adjustment.orientation(dict(axes=[u,v]),front,model,first,last)['ok'],
          'invalid closed bisector')
    return dict(start_q=a.tolist(),hypothetical_q=b.tolist(),travel_mm=travel,closed_mm=closed,
                clearance_mm=gap,target_m=end.tolist(),loss_mm=loss,shift_mm=1000.*shift,
                digest=view['digest'],bisector=True)


def common(*args):
    try:
        return COMMON(*args)
    except ValueError as exc:
        if str(exc)!='no shared direction at joint estimate':
            raise
    # No new observation and no retry of a physical action. The geometry and all six
    # independent direction checks are evaluated by the original common-frame solver.
    with patch.object(baseline.current,'PROJECT',project):
        return COMMON(*args)


def propose(d,n,station,model,limits,protocol,settings,mode):
    check(mode in MODES,'wrong optical comparison')
    args = (d,n,station,model,limits,protocol,settings,mode)
    if mode=='original':
        return previous.propose(*args)
    with patch.object(baseline.common,'balanced',common):
        return previous.propose(*args)
