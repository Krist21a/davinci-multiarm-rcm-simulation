"""Estimate the visible sheet direction across stationary frames without changing tool constraints."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import phase4_chain_consensus as current
from phase4_chain_consensus import chain,path,session,control,check,adjustment
from phase4_chain_control import geo,distance,clearance,direction_error,tags,STEPS


def estimate(views,reference):
    """A common material frame must fit the intact orientation and every local observation."""
    check(len(views) in (2,4) and len({v['digest'] for v in views})==len(views),'missing independent direction')
    axes = control.consensus(views)
    def delta(a,b):
        return max(direction_error(u,v) for u,v in zip(a[:2],b[:2],strict=True))
    measured = [[o['u'],o['v']] for o in views]
    residual = [delta(x,axes) for x in measured]
    original = [delta(x,reference['axes']) for x in measured]
    drift = delta(axes,reference['axes'])
    spread = max(delta(a,b) for a in measured for b in measured)
    check(drift<=2. and spread<=2. and max(residual)<=2.,'inconsistent local direction')
    return axes,dict(residual_deg=residual,raw_deg=original,drift_deg=drift,spread_deg=spread)


def near(d,n,station,model,limits,protocol,settings):
    cycle = d['cycles'][str(n)]
    keys = tags(n)[:2]
    uncut = d['observations']['settled']
    frames,rows = [cycle['images'][k] for k in keys],[d[k] for k in keys]
    reference = adjustment.reference.reference(uncut,station)
    views = path.pair(frames,rows,station,model,'near')
    plan = cycle['approach']
    _,angles = estimate(views,reference)
    check(plan['prefix']==views[-1]['prefix'] and len(plan['views'])==len(plan['digests'])==2
          and len(set(plan['digests']+[o['digest'] for o in views]+[reference['digest']]))==5
          and reference['sensor']==plan['sensor']==rows[0]['shutter']['sensor']
          and reference['stamp']<plan['stamp'] and rows[0]['steps']==plan['steps']+15
          and rows[0]['shutter']['serial']==plan['serial']+1 and abs(rows[0]['stamp']-plan['stamp']-.75)<1.e-7
          and np.allclose(views[-1]['q'],plan['goal_q'],rtol=0.,atol=1.e-6),'changed approach')
    for o in views:
        check(all(distance(o['target'],np.asarray(r['target']))<=.40
                      and max(direction_error(o[k],np.asarray(r[k])) for k in ('u','v'))<=2.
                      for r in plan['views']),'changed target or direction')
        pose = model.pose(o['q'])
        seen = pose.copy()
        seen[:,3] = o['tip']
        check(all(control.stage.geometry(model,p,o['front'],o['u'],o['v'])['ok'] and
              control.stage.alignment(model,p,o['front'],o['u'],o['v'])['admissible'] for p in (pose,seen)),
              'unconfirmed closed position')
    choice = current.proposal(uncut,frames,rows,station,model,limits,protocol,settings)
    candidates = [current.PROJECT(views[0],model,limits,protocol,settings),choice]
    start,end = [np.asarray(candidates[-1][k]) for k in ('start_q','hypothetical_q')]
    margins = path.common_start(views,model,limits,start,.40)
    for o in views:
        for ref in (reference,dict(axes=[o['u'],o['v']])):
            check(adjustment.orientation(ref,o['front'],model,model.pose(start),model.pose(end))['ok'],
                  'no common blade direction')
    return dict(margins,direction=angles,prefix=plan['prefix'],goal_q=start.tolist(),candidates=candidates,
                digests=[o['digest'] for o in views])


def prepare(d,n,station,model,limits):
    cycle = d['cycles'][str(n)]
    plan,evidence = cycle['approach'],cycle['near']
    ref = adjustment.reference.reference(d['observations']['settled'],station)
    keys = tags(n)[:4]
    frames,rows = [cycle['images'][k] for k in keys],[d[k] for k in keys]
    seen = [v for i in (0,2) for v in path.pair(frames[i:i+2],rows[i:i+2],station,model,'near')]
    ids = [v['digest'] for v in seen]+plan['digests']+[ref['digest']]
    check(len(set(ids))==7 and ids[:2]==evidence['digests'] and all(v['prefix']==plan['prefix']
          for v in seen) and all(row['shutter']['sensor']==ref['sensor'] and row['steps']==plan['steps']+STEPS[i]
          and row['shutter']['serial']==plan['serial']+i+1
          and abs(row['stamp']-plan['stamp']-.05*STEPS[i])<1.e-7 for i,row in enumerate(rows)),
          'changed prefix, timing or view')
    proposal = evidence['candidates'][-1]
    q,end = [geo.array(proposal[k],(6,)) for k in ('start_q','hypothetical_q')]
    initial,terminal = model.pose(q),model.pose(end)
    axes,evidence_angles = estimate(seen,ref)
    check(proposal['start_q']==evidence['goal_q'] and np.allclose(q,seen[-1]['q'],rtol=0.,atol=1.e-6)
          and .2<=proposal['travel_mm']<=2. and all(geo.in_limits(j,limits,3.) for j in np.linspace(q,end,16)),
          'different staged position')
    facts = []
    for view in seen:
        check(all(distance(view['target'],z['target'])<=.40 for z in seen),'changed optical station')
    for o in seen[2:]:
        optical = initial.copy()
        optical[:,3] = o['tip']
        for pose in (optical,initial):
            check(clearance(model,pose,o['front'],o['v'])>=.40 and all(
                adjustment.orientation(dict(axes=a),o['front'],model,pose,terminal)['ok']
                for a in (ref['axes'],axes)),'unverified clearance or direction')
        check((terminal[:,3]-initial[:,3])@o['v']>0. and distance(terminal[:,3],o['target'])<=.40,
              'unsupported endpoint')
        facts.append(dict(digest=o['digest'],drift_mm=distance(o['target'],seen[1]['target'])))
    return dict(q=q.tolist(),end_q=end.tolist(),travel_mm=proposal['travel_mm'],ids=ids,
                direction=evidence_angles,stamp=rows[-1]['stamp'],sensor=ref['sensor'],axes=axes.tolist(),facts=facts,
                targets=[o['target'].tolist() for o in seen[2:]])


@contextmanager
def development():
    with patch.multiple(chain,prepare=prepare,near=near):
        yield


def worker(out,lua,port,jobs):
    with current.development(),development(),patch.object(session,'Trial',current.Trial):
        return session.worker(out,lua,port,jobs)


script,seal,MODE = current.script,current.seal,current.MODE
