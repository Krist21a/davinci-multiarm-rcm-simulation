"""Paired parked-view hypotheses for independent evaluation only. No jaw or motion interface."""
import numpy as np

import phase4_chain_direction as direction
import phase4_third_fit as fit
from phase4_third_fit import path,adjustment,check,geo,distance,clearance

MODES = ('absolute','relative','intact')


def geometry(views,reference,approach,model,limits,settings,mode):
    """Plan from the two real parked observations. A proposed approach pose is not a near observation."""
    check(mode in MODES and settings['5']==[4.75,.30] and len(views)==2 and
          [v['digest'] for v in views]==approach['digests'] and approach['prefix']==5 and
          len({reference['digest'],*approach['digests']})==3,'unbound geometry')
    u,v = geo.orthogonal(reference['axes'])[:2]
    x,z = fit.direction(model,reference,views)
    pivot = model.blade_local()[0][0]
    line = -np.column_stack((x,np.cross(z,x),z))@pivot
    check(line@v>.009 and 0.<line@u<.001,'wrong blade axis')
    lever = .001*settings['5'][1]*7.*float((line@u)/(line@v))
    check(0.<lever<.0003,'inadmissible lever')
    original = model.pose(views[-1]['q'])[:,3]
    tip = np.mean([q['tip'] for q in views],axis=0)
    correction = np.zeros(3) if mode=='absolute' else original-tip
    target = np.mean([q['target'] for q in views],axis=0)
    front = np.mean([q['front'] for q in views],axis=0)+correction
    width = float((target-reference['centre'])@u)
    check(abs(width)<=.0004 and .002<(target-reference['centre'])@v<.005,'inconsistent intact datum')
    aim = target+correction+lever*u
    if mode=='intact':
        # Match the third placement's equal weighting of intact and local transverse stations.
        aim -= (.5*width+correction@u)*u
    ideal = front-.001*v
    check((aim-ideal)@v>.0002,'reversed approach')
    start,end,loss = fit.distribute(ideal,aim,0.)
    check(loss==0.,'shortening not allowed')
    near = geo.array(approach['goal_q'],(6,))
    a = path.stage.kinematics.solve(model,limits,near,start,x,z)
    b = path.stage.kinematics.solve(model,limits,a,end,x,z)
    first,last = model.pose(a),model.pose(b)
    closed = distance(model.pose(near)[:,3],first[:,3])
    travel = distance(first[:,3],last[:,3])
    check(closed<=.40 and .20<=travel<=2. and distance(start,first[:,3])<.01 and
          distance(end,last[:,3])<.01 and all(geo.in_limits(j,limits,3.) for j in
          (*np.linspace(near,a,16),*np.linspace(a,b,16))),'unsupported travel or IK')
    free = min(clearance(model,model.pose(j),origin,axis) for j in np.linspace(near,a,16)
               for origin,axis in [(front,v),*((q['front'],q['v']) for q in views)])
    check(free>=.40,'unconfirmed clearance')
    orientations = []
    for q in views:
        check((last[:,3]-first[:,3])@q['v']>0. and distance(last[:,3],q['target'])<=.40,
              'unconfirmed endpoint')
        for axes in (reference['axes'],*([o['u'],o['v']] for o in views)):
            proof = adjustment.orientation(dict(axes=axes),q['front'],model,first,last)
            check(proof['ok'],'unconfirmed orientation')
            orientations.append(proof)
    return dict(start_q=a.tolist(),end_q=b.tolist(),travel_mm=travel,closed_mm=closed,
                clearance_mm=free,width_mm=1000.*width,lever_mm=1000.*lever,mode=mode,
                max_start_mm=max(p['start']['error_mm'] for p in orientations),
                max_end_mm=max(distance(last[:,3],o['target']) for o in views),
                hinge_deg=max(m['hinge_deg'] for p in orientations for m in p['angles']),
                digests=approach['digests'],authority=False)


def disagreement(views,ref,model,plans):
    """Measured repeatability and model spread, with no confidence or clearance claim."""
    basis = geo.orthogonal(ref['axes'])
    a,b = views
    error = [model.pose(o['q'])[:,3]-o['tip'] for o in views]
    def delta(pair):
        return (1000.*(basis@(pair[1]-pair[0]))).tolist()
    endpoints = [model.pose(np.asarray(p['end_q']))[:,3] for p in plans.values()]
    spread = [distance(x,y) for j,x in enumerate(endpoints) for y in endpoints[:j]]
    return dict(front_mm=delta([a['front'],b['front']]),
                relative_front_mm=delta([o['front']-o['tip'] for o in views]),
                target_mm=delta([a['target'],b['target']]),
                relative_target_mm=delta([o['target']-o['tip'] for o in views]),
                mean_correction_mm=(1000.*(basis@np.mean(error,axis=0))).tolist(),
                tip_difference_mm=delta(error),endpoint_spread_mm=max(spread,default=None))


def propose(frames,rows,uncut,station,model,limits,settings):
    check(len(frames)==len(rows)==2 and len({r['digest'] for r in rows})==2 and
          all(f['result']['digest']==r['digest'] and f['result']['bound'] for f,r in zip(frames,rows,strict=True)),
          'opaque or repeated source')
    report = dict(images=[r['digest'] for r in rows],ticks=[r['steps'] for r in rows],
                  approach=None,views=None,plans={},refusals={},authority=False)
    try:
        ref = adjustment.reference.reference(uncut,station)
        check(ref['sensor']==rows[0]['shutter']['sensor'] and ref['stamp']<rows[0]['stamp']
              and ref['digest'] not in report['images'],'unverified original axes')
        observed = path.pair(frames,rows,station,model,'remote')
        check(all(o['prefix']==5 for o in observed),'unexpected slit prefix')
        report['views'] = [{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in o.items()}
                           for o in observed]
        approach = path.approach(frames,rows,station,model,limits)
        check(approach['repeat_mm']<=.40 and approach['prefix']==5,'inconsistent new targets')
        _,angles = direction.estimate(observed,ref)
        report.update(approach=approach,angles=angles)
    except ValueError as exc:
        report['refusals']['approach'] = str(exc)
        return report
    for mode in MODES:
        try:
            report['plans'][mode] = geometry(observed,ref,approach,model,limits,settings,mode)
        except ValueError as exc:
            report['refusals'][mode] = str(exc)
    report['disagreement'] = disagreement(observed,ref,model,report['plans'])
    return report
