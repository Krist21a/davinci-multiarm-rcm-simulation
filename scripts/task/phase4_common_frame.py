"""A common optical basis only when all three independently observed blade directions fail."""
import numpy as np
from unittest.mock import patch

import phase4_terminal_hold as prior
from phase4_terminal_hold import current,chain,check

ORIGINAL = current.proposal


def balanced(uncut,frames,rows,station,model,limits,protocol,settings):
    ref = current.adjustment.reference.reference(uncut,station)
    a,b = current.path.pair(frames,rows,station,model,'near')
    check(a['prefix']==b['prefix']==7 and ref['stamp']<rows[0]['stamp']
          and ref['sensor']==rows[0]['shutter']['sensor']
          and ref['digest'] not in (a['digest'],b['digest']),'changed or repeated reference')
    views = (a,b,dict(u=ref['axes'][0],v=ref['axes'][1]))
    u,v,_ = current.control.consensus(views)
    tip = model.pose(b['q'])[:,3]
    relative = {k:tip+.5*((a[k]-a['tip'])+(b[k]-b['tip'])) for k in ('target','front')}
    centre = dict(b,**relative,tip=tip,u=u,v=v,pitch=.5*(a['pitch']+b['pitch']))
    candidate = current.PROJECT(centre,model,limits,protocol,settings)
    start,end = [np.asarray(candidate[k]) for k in ('start_q','hypothetical_q')]
    current.path.common_start((a,b),model,limits,start,.40)
    initial,terminal = model.pose(start),model.pose(end)
    checks = [current.adjustment.orientation(dict(axes=[o['u'],o['v']]),z['front'],model,initial,terminal)
              for o in views for z in (a,b)]
    check(all(item['ok'] for item in checks),'no shared direction at joint estimate')
    worst = max(angle['hinge_deg'] for item in checks for angle in item['angles'])
    return dict(candidate,basis='joint',maximum_hinge_deg=worst,sources=[ref['digest'],a['digest'],b['digest']])


def propose(*args):
    try:
        return ORIGINAL(*args)
    except ValueError as exc:
        if str(exc)!='no feasible shared blade direction':
            raise
    return balanced(*args)


def near(d,n,*args):
    if n!=3:
        return prior.near(d,n,*args)
    with patch.object(current,'proposal',propose):
        return prior.near(d,n,*args)
