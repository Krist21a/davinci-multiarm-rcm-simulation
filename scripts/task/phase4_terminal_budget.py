"""Use the remaining optical budget when choosing the last closed pose. No authority to move."""
import numpy as np

import phase4_chain_visible as live
from phase4_chain_control import path,check,geo,adjustment,tags,distance

MODES = ('restage','split','shorten')
MARGIN_MM = .02


def budget(verdict):
    check(verdict['status']=='BELOW_CERT' and verdict['prefix']==7 and verdict['closures']==3
          and verdict['token']==[3,29] and 0.<verdict['primary']<=verdict['upper']<9.,
          'no terminal approach permission')
    return min(2.,9.5-verdict['upper'])-MARGIN_MM


def fit(start,end,cap,mode):
    check(mode in MODES and .20<=cap<2.,'invalid remaining budget')
    step = end-start
    mm = float(np.linalg.norm(step)*1000.)
    check(.20<=mm<=2.,'invalid initial approach')
    trim = max(0.,mm-cap)
    fraction = dict(restage=1.,split=.5,shorten=0.)[mode]
    return start+step*(trim*fraction/mm),end-step*(trim*(1.-fraction)/mm),trim


def plan(d,n,station,model,limits,protocol,settings,mode):
    check(n==3 and d['fourth']['accepted'],'missing fourth visit')
    cap = budget(d['fourth']['verdict'])
    prior = live.near(d,n,station,model,limits,protocol,settings)
    cycle = d['cycles']['3']
    keys = tags(n)[:2]
    views = path.pair([cycle['images'][k] for k in keys],[d[k] for k in keys],station,model,'near')
    ref = adjustment.reference.reference(d['observations']['settled'],station)
    choice = prior['candidates'][-1]
    q,goal = (geo.array(choice[k],(6,)) for k in ('start_q','hypothetical_q'))
    a,b = model.pose(q),model.pose(goal)
    p0,p1,trim = fit(a[:,3],b[:,3],cap,mode)
    def solve(q,pose,position):
        if np.array_equal(position,pose[:,3]):
            return q
        updated = path.stage.kinematics.solve(model,limits,q,position,pose[:,0],pose[:,2])
        check(distance(model.pose(updated)[:,3],position)<.01,'closed pose solver miss')
        return updated
    start,end = solve(q,a,p0),solve(goal,b,p1)
    margins = path.common_start(views,model,limits,start,.40)
    initial,terminal = model.pose(start),model.pose(end)
    travel = distance(initial[:,3],terminal[:,3])
    check(.20<=travel<=cap+.01 and all(geo.in_limits(j,limits,3.) for j in np.linspace(start,end,16)),
          'no stroke within remaining allowance')
    angles = []
    for o in views:
        check(o['prefix']==7 and distance(terminal[:,3],o['target'])<=.40
              and (terminal[:,3]-initial[:,3])@o['v']>0.,'unsupported final aim')
        for axes in (ref['axes'],*([v['u'],v['v']] for v in views)):
            orient = adjustment.orientation(dict(axes=axes),o['front'],model,initial,terminal)
            check(orient['ok'],'unverified final orientation')
            angles.extend(x['hinge_deg'] for x in orient['angles'])
    updated = dict(choice,start_q=start.tolist(),hypothetical_q=end.tolist(),target_m=p1.tolist(),
                   travel_mm=travel,closed_mm=margins['travel_mm'],clearance_mm=margins['min_clearance_mm'],
                   maximum_hinge_deg=max(angles))
    # Subsequent staged captures, open checks and the single-use advance reservation remain mandatory.
    return dict(prior,**margins,goal_q=updated['start_q'],candidates=[prior['candidates'][0],updated],
                budget=dict(mode=mode,limit_mm=cap+MARGIN_MM,trim_mm=trim,
                            approach_mm=distance(a[:,3],initial[:,3]),setback_mm=distance(b[:,3],terminal[:,3])))
