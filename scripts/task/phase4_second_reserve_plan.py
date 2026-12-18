"""Offline second-stroke candidate. Use only the two optical approach frames and joint readback."""
from unittest.mock import patch

import numpy as np

import phase4_second_live as live
from phase4_second_live import dual,control,check

NEAR = dict(material=0.026960902023705872,metal=live.METAL)
MODES = ('baseline','first','middle')


def poses(model,choice):
    return [model.pose(np.asarray(choice[k])) for k in ('start_q','hypothetical_q')]


def forecast(views,measures,ref,model,choice):
    """Move only the observed metal by the planned change of position."""
    start,end = poses(model,choice)
    axes = control.consensus(views)
    result = []
    for o,m in zip(views,measures,strict=True):
        residual = o['tip']-model.pose(o['q'])[:,3]
        projected = dict(o,tip=start[:,3]+residual)
        seen = start.copy()
        seen[:,3],face = dual.corrected(projected,m,NEAR,start[:,3])
        states = [control.adjustment.orientation(dict(axes=a),face,model,pose,end)['start']
                  for a in (ref['axes'],axes) for pose in (start,seen)]
        try:
            dual.verify(projected,m,NEAR,model,start,end,ref,axes)
            accepted = True
        except ValueError:
            accepted = False
        result.append(dict(digest=o['digest'],correction_mm=m['difference_mm']-NEAR['material'],
                           error_mm=max(s['error_mm'] for s in states),accepted=accepted))
    return result


def allowance(predicted):
    check(len(predicted)==2 and predicted[0]['digest']!=predicted[1]['digest'],'missing independent approach')
    if not all(v['error_mm']>.40 and v['correction_mm']<0. and not v['accepted'] for v in predicted):
        return 0.
    # Midway between raw and corrected fronts, within the overlap of the two observations.
    return min(.15,.5*min(-v['correction_mm'] for v in predicted))


def candidates(initial,plan,frames,rows,station,model,limits,protocol,settings):
    args = initial,plan,frames,rows,station,model,limits,protocol,settings
    old = live.closed(*args)
    original = dict(proposal=old,retreat_mm=0.)
    out = {k:original for k in MODES}
    views = list(dual.path.pair(frames,rows,station,model,'near'))
    ref = control.adjustment.reference.reference(initial,station)
    try:
        measures = [live.measurement(f,o,station) for f,o in zip(frames,views,strict=True)]
        baseline = forecast(views,measures,ref,model,old['choice'])
    except ValueError as exc:
        return dict(plans=out,reason=str(exc),approach=[])
    bound = allowance(baseline)
    accepted = []
    if bound>0.:
        project = dual.joint.PROJECT
        for fraction in (.25,.5,.75,1.):
            shift = bound*fraction

            def revised(o,*inputs):
                check(o['prefix']==3 and 0.<shift<=.15,'wrong stroke or aim change')
                return project(dict(o,target=o['target']-.001*shift*o['v']),*inputs)

            try:
                with patch.object(dual.joint,'PROJECT',revised):
                    proposal = live.closed(*args)
                after = forecast(views,measures,ref,model,proposal['choice'])
            except ValueError:
                continue
            if all(v['accepted'] for v in after):
                accepted.append(dict(proposal=proposal,retreat_mm=shift,forecast=after))
        if accepted:
            out['first'] = accepted[0]
            if accepted[-1]['retreat_mm']==bound:
                out['middle'] = accepted[-1]
    return dict(plans=out,approach=baseline,bound_mm=bound)
