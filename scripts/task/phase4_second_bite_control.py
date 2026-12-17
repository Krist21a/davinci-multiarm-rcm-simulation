"""One markerless second stroke from recent optical observations and joint readback."""
import numpy as np

import phase4_functional_path as policy
from phase4_functional_path import adjustment,geo,stage,path,direction_error,clearance,distance,check
from phase4_second_approach import digest,chart_reader

NEAR = ('next_near','next_confirm')
STAGED = ('staged','staged_confirm')
OPEN = ('second_open','second_arrival')
POST = ('second_post','second_park')
EXTRA = OPEN+POST
STEPS = (284,299,352,353)


def reading(data,key,index,station,model):
    frame,row = data['landmarks'][key],data[key]
    R,t = geo.orthogonal(station['cam_R']),geo.array(station['cam_t'],(3,))
    result = path.reading(frame,row,R,t,model)
    check(row['steps']==(264,265,280,281)[index] and row['shutter']['serial']==13+index
          and row['consumed'] and frame['result']['chart']['state']=='near','wrong closed view')
    return result


def consensus(observations):
    # A single material basis across the two measured instrument positions.
    u,v = [np.mean([o[k] for o in observations],axis=0) for k in ('u','v')]
    u /= np.linalg.norm(u)
    v -= (v@u)*u
    v /= np.linalg.norm(v)
    return geo.orthogonal([u,v,np.cross(u,v)])


def prepare(data,station,model,limits,protocol,settings):
    item = data['adjustment']
    ref = adjustment.reference.reference(data['observations']['settled'],station)
    view = data['landmarks']
    plan = data['continuation']['plan']
    proof = policy.closed_start(data['observations']['settled'],plan,[view[k] for k in NEAR],
                                [data[k] for k in NEAR],station,model,limits,protocol,settings)
    check(item['issued'] and item['proposal']==proof==data['continuation']['evidence']
          and data['continuation']['issued'] and data['continuation']['confirmed']
          and data['second']['accepted'] and data['second']['verdict']['prefix']==3
          and data['second']['verdict']['status']=='BELOW_CERT'
          and data['second']['verdict']['closures']==1,'unconfirmed second stage')
    observed = [reading(data,k,i,station,model) for i,k in enumerate(NEAR+STAGED)]
    records = [data[k] for k in NEAR+STAGED]
    ids = [o['digest'] for o in observed]+plan['digests']+[ref['digest']]
    check(len(set(ids))==7 and all(r['shutter']['sensor']==ref['sensor'] and
          abs(r['stamp']-plan['stamp']-.05*(r['steps']-249))<1.e-7 for r in records),
          'reused or stale closed images')
    # Reuse exactly the candidate constrained by both near views. No endpoint replanning after opening.
    candidate = adjustment.restage.single(view[NEAR[-1]],records[1],station,model,limits,protocol,settings)
    q,end = [geo.array(candidate[k],(6,)) for k in ('start_q','hypothetical_q')]
    check(candidate['start_q']==proof['goal_q'] and 0.<candidate['travel_mm']<=2.
          and all(geo.in_limits(j,limits,3.) for j in np.linspace(q,end,16))
          and np.array_equal(observed[2]['q'],observed[3]['q'])
          and np.allclose(observed[3]['q'],q,rtol=0.,atol=1.e-6),'different adjusted start')
    start,finish = model.pose(q),model.pose(end)
    axes = consensus(observed)
    facts = []
    for o in observed:
        check(max(direction_error(o[k],a) for k,a in zip(('u','v'),ref['axes'][:2],strict=True))<=2.
              and all(distance(o['target'],z['target'])<=.40 for z in observed),
              'changed heading or optical target')
    for r,o in zip(records[2:],observed[2:],strict=True):
        seen = start.copy()
        seen[:,3] = o['tip']
        front = o['front']
        for pose in (start,seen):
            check(clearance(model,pose,front,o['v'])>=.40 and
                  all(adjustment.orientation(dict(axes=a),front,model,pose,finish)['ok']
                      for a in (ref['axes'],axes)),'unverified blade direction or clearance')
        check((finish[:,3]-start[:,3])@o['v']>0. and distance(finish[:,3],o['target'])<=.40,
              'unbound stroke endpoint')
        facts.append(dict(digest=r['digest'],drift_mm=distance(o['target'],observed[1]['target']),
                          angles=stage.alignment(model,start,front,o['u'],o['v'])))
    return dict(q=q.tolist(),end_q=end.tolist(),travel_mm=candidate['travel_mm'],ids=ids,
                stamp=records[-1]['stamp'],sensor=ref['sensor'],axes=axes.tolist(),facts=facts,
                targets=[o['target'].tolist() for o in observed[2:]])


def inspect_image(record,frame,proof,index,station,model):
    item = frame['result']
    stamp = proof['stamp']+.05*(STEPS[index]-281)
    check(record['stamp']==record['shutter']['stamp'] and abs(record['stamp']-stamp)<1.e-7
          and record['steps']==STEPS[index] and record['shutter']['serial']==17+index
          and record['shutter']['sensor']==proof['sensor'] and item['bound'] is True
          and digest(item['digest']) and item['digest']==record['digest']
          and item['digest'] not in proof['ids'],'unbound optical update')
    R,t = geo.orthogonal(station['cam_R']),geo.array(station['cam_t'],(3,))
    q = geo.array(record['q'],(6,))
    pose = model.pose(q)
    tip = R@geo.array(item['tip_m'],(3,))+t
    error = distance(tip,pose[:,3])
    check(error<=.40,'blade position contradicted by WORK')
    if index<2:
        check(item['jaw']=='open' and np.allclose(record['jaws'],.5,atol=1.e-6,rtol=0.)
              and np.allclose(q,proof['end_q' if index else 'q'],atol=1.e-6,rtol=0.),
              'missing stationary open pose')
        if index:
            check(all(distance(tip,np.asarray(p))<=.40 for p in proof['targets']),'open blade missed target')
        return dict(digest=item['digest'],encoder_mm=error,tip_m=tip.tolist())
    mark = item['landmark']
    check(item['jaw']=='closed' and np.allclose(record['jaws'],0.,atol=1.e-6,rtol=0.)
          and item['chart'] and item['chart']['state']=='remote' and mark
          and chart_reader.landmark(item['chart'])==mark and mark['prefix']==5
          and not mark['cross_checked'],'unconfirmed visual progress after second bite')
    return dict(digest=item['digest'],encoder_mm=error,prefix=mark['prefix'],point_m=mark['point_m'])
