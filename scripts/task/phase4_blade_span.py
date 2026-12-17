"""Reconcile the transverse datum across the slit before placing a closed blade.

Use the registered optical heading and lever. The real jaw is still shut. The next
two measured frames, live extent veto and motion guards remain mandatory.
"""
from unittest.mock import patch

import numpy as np

import phase4_joint_restage as baseline
import phase4_terminal_budget as budget
from phase4_terminal_budget import live,path,check,geo,adjustment,tags,distance

MODES = ('original', 'current_split', 'shared_split', 'entry_split',
         'current_restage', 'shared_restage', 'entry_restage')
NEAR = live.near


def transverse(ref,views,tip,line,datum):
    """Project the two current observations and intact reference onto the registered width axis."""
    u,v = geo.orthogonal(ref['axes'])[:2]
    tip,line = geo.array(tip,(3,)),geo.array(line,(3,))
    check(datum in ('current','shared','entry') and len(views)==2
          and all(o['prefix']==7 for o in views) and line@v>.009,'wrong span or direction')
    points = [geo.array(o['target'],(3,)) for o in views]
    entrance = geo.array(ref['entrance'],(3,))
    span = float(np.mean([(p-entrance)@v for p in points]))
    offsets = np.array([(p-entrance)@u for p in points])
    check(.003<span<.0095 and max(abs(offsets))<=.0004 and distance(*points)<=.40,
          'current slit contradicts reference')
    # The intact observation is one independent location, as is the current near pair.
    mean = float(np.mean(offsets))
    origin = entrance+dict(current=1.,shared=.5,entry=0.)[datum]*mean*u
    slope = float((line@u)/(line@v))
    shift = .25*.009*slope
    check(0.<shift<.00030,'invalid transverse lever')
    end = tip+u*(shift-float((tip-origin)@u))
    check(distance(tip,end)<=.30,'excessive change of aim')
    entry = end-line*float(((end-entrance)@v)/(line@v))
    check((entry-entrance)@u<0. and all((end-p)@u>0. for p in points),
          'blade fails to straddle the measured centreline')
    return end,dict(datum=datum,span_mm=1000.*span,lever_mm=1000.*shift,
                    entrance_mm=float((entry-entrance)@u)*1000.,
                    distal_mm=[float((end-p)@u)*1000. for p in points],
                    correction_mm=float((end-tip)@u)*1000.,
                    digests=[ref['digest'],*(o['digest'] for o in views)])


def placement(d,n,station,model,limits,protocol,settings,datum):
    prior = NEAR(d,n,station,model,limits,protocol,settings)
    keys = tags(n)[:2]
    cycle = d['cycles']['3']
    views = path.pair([cycle['images'][k] for k in keys],[d[k] for k in keys],station,model,'near')
    ref = adjustment.reference.reference(d['observations']['settled'],station)
    original = d['observations']['settled']['call']['result']
    front = geo.orthogonal(station['cam_R'])@geo.array(original['front_m'],(3,))+geo.array(station['cam_t'],(3,))
    # The intact calibrated centre is forward of the actual entrance. Move back along the
    # observed length axis to measure the lateral crossing at the near edge.
    v = ref['axes'][1]
    ref['entrance'] = ref['centre']+v*((front-ref['centre'])@v)
    choice = prior['candidates'][-1]
    check(choice['sources']==[ref['digest'],*prior['digests']] and prior['prefix']==7,
          'unbound terminal location')
    q,end = (geo.array(choice[k],(6,)) for k in ('start_q','hypothetical_q'))
    start,last = model.pose(q),model.pose(end)
    target,span = transverse(ref,views,last[:,3],-last[:,:3]@model.blade_local()[0][0],datum)
    updated = path.stage.kinematics.solve(model,limits,end,target,last[:,0],last[:,2])
    pose = model.pose(updated)
    amount = distance(start[:,3],pose[:,3])
    check(distance(target,pose[:,3])<.01 and .2<=amount<=2. and
          all(geo.in_limits(j,limits,3.) for j in np.linspace(q,updated,16)),'invalid optical displacement')
    for o in views:
        check(distance(pose[:,3],o['target'])<=.40 and all(
              adjustment.orientation(dict(axes=a),o['front'],model,start,pose)['ok']
              for a in (ref['axes'],[o['u'],o['v']])),'changed terminal clearance')
    candidate = dict(choice,hypothetical_q=updated.tolist(),travel_mm=amount,target_m=target.tolist(),
                     shift_mm=span['lever_mm'],span=span)
    return dict(prior,candidates=[prior['candidates'][0],candidate])


def propose(d,n,station,model,limits,protocol,settings,mode):
    check(n==3 and mode in MODES,'unknown comparison')
    args = (station,model,limits,protocol,settings)
    if mode=='original':
        return baseline.near(d,n,*args)
    datum,fit = mode.split('_')
    online = dict(d,fourth=baseline.distal.previous.canonical(d['fourth']))
    def stage(*a):
        return placement(*a,datum)
    with patch.object(live,'near',stage):
        try:
            return budget.plan(online,n,*args,fit)
        except ValueError as exc:
            if str(exc)!='no feasible shared blade direction':
                raise
        with patch.object(baseline.current,'proposal',baseline.common.balanced):
            return budget.plan(online,n,*args,'restage')
