"""Development-only common motion feasibility from two independent closed images.

This has no arm or simulation access. A feasible approach still needs fresh near
views and a matching first-stroke review. Only closed poses can be returned.
"""
import numpy as np

import phase4_second_approach as path
import phase4_second_adjustment as adjustment
from phase4_second_approach import geo,stage,check,direction_error,distance,clearance


def measurements(frames,rows,station,model,near):
    check(len(frames)==len(rows)==2 and abs(rows[1]['stamp']-rows[0]['stamp']-.05)<1.e-7
          and rows[0]['shutter']['sensor']==rows[1]['shutter']['sensor']
          and rows[0]['digest']!=rows[1]['digest'] and np.array_equal(rows[0]['q'],rows[1]['q']),
          'stale or moving WORK pair')
    R,t = geo.orthogonal(station['cam_R']),geo.array(station['cam_t'],(3,))
    observations = []
    for i,(frame,row) in enumerate(zip(frames,rows,strict=True)):
        check(row['steps']==(264 if near else 248)+i and row['consumed'] is True
              and row['shutter']['serial']==(13 if near else 11)+i,'wrong WORK sequence')
        obs = path.reading(frame,row,R,t,model)
        check(frame['result']['chart']['state']==('near' if near else 'remote'),'wrong view')
        observations.append(obs)
    a,b = observations
    check(max(direction_error(a[k],b[k]) for k in ('u','v'))<=2.,'different optical directions')
    repeat = distance(a['target'],b['target'])
    centre = distance(*(o['target']+.0001*o['v'] for o in observations))
    return observations,dict(target_mm=repeat,midpoint_mm=centre,precise_pair=max(repeat,centre)<=.05)


def common_start(observations,model,limits,goal,budget_mm):
    q = observations[-1]['q']
    pose = model.pose(goal)
    travel = distance(model.pose(q)[:,3],pose[:,3])
    check(0.<=travel<=budget_mm,'closed travel exceeded')
    margins = []
    for j in np.linspace(q,goal,16):
        check(geo.in_limits(j,limits,3.),'outside motion envelope')
        for item in observations:
            margins.append(clearance(model,model.pose(j),item['front'],item['v']))
    check(min(margins)>=.40,'closed clearance lost')
    for item in observations:
        front,u,v = (item[k] for k in ('front','u','v'))
        check(stage.geometry(model,pose,front,u,v)['ok']
              and stage.alignment(model,pose,front,u,v)['admissible'],'no common closed pose')
    return dict(travel_mm=travel,min_clearance_mm=min(margins))


def approach(frames,rows,station,model,limits):
    """Both images must support the same trajectory. Only the latest image proposes it."""
    observations,comparison = measurements(frames,rows,station,model,False)
    now = observations[-1]
    check(all(.004<(o['front']-o['tip'])@o['v']<.013 for o in observations),'not parked')
    goal,_ = stage.previous.approach(model,limits,now['q'],now['front'],now['u'],now['v'])
    margins = common_start(observations,model,limits,goal,13.)
    check(0.<margins['travel_mm']<13.,'invalid approach travel')
    return dict(margins,goal_q=goal.tolist(),comparison=comparison,sensor=rows[-1]['shutter']['sensor'],
                stamp=rows[-1]['stamp'],digests=[o['digest'] for o in observations],
                views=[{k:o[k].tolist() for k in ('target','u','v')} for o in observations])


def closed_start(uncut,approach_record,frames,rows,station,model,limits,protocol,settings):
    """The prior and current images each constrain the same closed start and planned direction."""
    observations,comparison = measurements(frames,rows,station,model,True)
    ref = adjustment.reference.reference(uncut,station)
    digests = [o['digest'] for o in observations]
    check(len(set(digests+approach_record['digests']+[ref['digest']]))==5
          and ref['sensor']==approach_record['sensor']==rows[0]['shutter']['sensor']
          and ref['stamp']<approach_record['stamp']
          and abs(rows[0]['stamp']-approach_record['stamp']-.75)<1.e-7
          and np.allclose(observations[-1]['q'],approach_record['goal_q'],atol=1.e-6,rtol=0.)
          and len(approach_record['views'])==2,'missing fresh near views')
    for o in observations:
        for prior in approach_record['views']:
            check(distance(o['target'],geo.array(prior['target'],(3,)))<=.40
                  and max(direction_error(o[k],geo.array(prior[k],(3,))) for k in ('u','v'))<=2.,
                  'near and parked views disagree')
        check(max(direction_error(o[k],a) for k,a in zip(('u','v'),ref['axes'][:2],strict=True))<=2.,
              'inconsistent with uncut view')
        pose = model.pose(o['q'])
        image = pose.copy()
        image[:,3] = o['tip']
        for p in (pose,image):
            check(stage.geometry(model,p,o['front'],o['u'],o['v'])['ok']
                  and stage.alignment(model,p,o['front'],o['u'],o['v'])['admissible'],
                  'near clearance or direction refused')
    candidates = [adjustment.restage.single(f,r,station,model,limits,protocol,settings)
                  for f,r in zip(frames,rows,strict=True)]
    start,goal = [geo.array(candidates[-1][key],(6,)) for key in ('start_q','hypothetical_q')]
    first,last = model.pose(start),model.pose(goal)
    margins = common_start(observations,model,limits,start,.40)
    for o in observations:
        check(adjustment.orientation(ref,o['front'],model,first,last)['ok'] and
              adjustment.orientation(dict(axes=[o['u'],o['v']]),o['front'],model,first,last)['ok'],
              'no common blade direction')
    comparison.update(start_mm=distance(*(model.pose(np.asarray(p['start_q']))[:,3] for p in candidates)),
                      aim_mm=distance(*(np.asarray(p['target_m']) for p in candidates)))
    comparison['precise_proposal'] = max(comparison['start_mm'],comparison['aim_mm'])<=.05
    return dict(margins,goal_q=start.tolist(),comparison=comparison,digests=digests)
