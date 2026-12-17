"""Continuation of the visual chain in a stepped P1 simulation. No simulator state as a target."""
import numpy as np

import phase4_stationary_entry as entry
import phase4_cut_progress as progress
import phase4_second_bite_control as control
from phase4_second_bite_control import check,geo,distance,clearance,direction_error,adjustment
from phase4_cut_progress import paired,path

VISITS = ('pair','second','third','fourth','fifth')
NAMES = ('near','confirm','stage','settled','open','arrival','post','park')
STEPS = (15,16,31,32,35,50,103,104)
# Relative step, number of additional WORK frames, duration, jaw command (None for travel).
ACTIONS = ((0,0,15,None),(16,2,15,None),(32,4,3,.5),(35,5,15,None),
           (50,6,8,0.),(58,6,15,None),(73,6,15,None),(88,6,15,None))


def tags(n):
    check(n in (2,3),'wrong continuation')
    return tuple(VISITS[n]+'_'+key for key in NAMES)


def previous(n):
    return control.EXTRA if n==2 else tags(n-1)[4:]


def adjacent(n,i):
    keys = tags(n)
    old = previous(n)
    return (('staged_confirm' if n==2 else tags(n-1)[3]),keys[0],keys[1],keys[2],
            old[0],keys[4],old[3],keys[6])[i]


def prior_views(d,n):
    return d['landmarks'] if n==2 else d['cycles'][str(n-1)]['images']


def approach(d,n,station,model,limits):
    last = d[VISITS[n]]
    verdict = last['verdict']
    keys = previous(n)[2:]
    plan = path.approach([prior_views(d,n)[k] for k in keys],[d[k] for k in keys],station,model,limits)
    check(last['accepted'] and last['stamp']==plan['stamp'] and last['sensor']==plan['sensor']
          and plan['digests']==[last['work']['post_digest'],last['work']['digest']]
          and last['work']['tick']==plan['serial']==4+8*n and plan['steps']==145+104*n
          and verdict['closures']==n and verdict['status']=='BELOW_CERT'
          and verdict['prefix']==plan['prefix']==2*n+1,'missing visual continuation')
    return plan


def near(d,n,station,model,limits,protocol,settings):
    cycle = d['cycles'][str(n)]
    keys = tags(n)[:2]
    ref = adjustment.reference.reference(d['observations']['settled'],station)
    return path.near(cycle['approach'],[cycle['images'][k] for k in keys],[d[k] for k in keys],
                     station,model,limits,protocol,settings,ref)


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
    axes = control.consensus(seen)
    check(proposal['start_q']==evidence['goal_q'] and np.allclose(q,seen[-1]['q'],rtol=0.,atol=1.e-6)
          and .2<=proposal['travel_mm']<=2. and all(geo.in_limits(j,limits,3.) for j in np.linspace(q,end,16)),
          'different staged position')
    facts = []
    for view in seen:
        check(max(direction_error(view[k],a) for k,a in zip(('u','v'),ref['axes'][:2],strict=True))<=2.
              and all(distance(view['target'],z['target'])<=.40 for z in seen),'changed optical station')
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
                stamp=rows[-1]['stamp'],sensor=ref['sensor'],axes=axes.tolist(),facts=facts,
                targets=[o['target'].tolist() for o in seen[2:]])


def inspect(row,frame,proof,n,i,station,model):
    result = frame['result']
    shot = row['shutter']
    check(i in range(4,8) and shot['stamp']==row['stamp'] and row['steps']==145+104*n+STEPS[i]
          and abs(row['stamp']-proof['stamp']-.05*(STEPS[i]-32))<1.e-7
          and shot['serial']==5+8*n+i and shot['sensor']==proof['sensor'] and result['bound']
          and result['digest']==row['digest'] and path.digest(row['digest'])
          and row['digest'] not in proof['ids'],'stale image')
    R,t = geo.orthogonal(station['cam_R']),geo.array(station['cam_t'],(3,))
    tip = R@geo.array(result['tip_m'],(3,))+t
    q = geo.array(row['q'],(6,))
    error = distance(tip,model.pose(q)[:,3])
    check(error<=.40,'tool contradicts image')
    value = dict(digest=row['digest'],encoder_mm=error,tip_m=tip.tolist())
    if i<6:
        check(result['jaw']=='open' and np.allclose(row['jaws'],.5,rtol=0.,atol=1.e-6)
              and np.allclose(q,proof['end_q' if i==5 else 'q'],rtol=0.,atol=1.e-6)
              and (i==4 or all(distance(tip,np.asarray(target))<=.40 for target in proof['targets'])),
              'unconfirmed open pose')
    else:
        check(result['jaw']=='closed' and row['jaws']==[0.,0.],'not parked closed')
        # A terminal slit has no next interior aim point. Only REVIEW can authorize withdrawal.
        if n==2:
            value['prefix'] = path.observe(frame,row,station,model,'remote')['prefix']
            check(value['prefix']==7,'missing progress before terminal stroke')
    return value


def work(d,n):
    cycle = d['cycles'][str(n)]
    arrival,post,park = tags(n)[5:]
    return progress.witness(d['anchor'],d['observations']['arrival'],d[VISITS[n]]['work'],
                            d[arrival],cycle['images'][arrival],[d[post],d[park]],cycle['gauge'],n+1)


def motion(cycle,i):
    if i==0:
        return cycle['approach']['goal_q']
    if i==1:
        return cycle['near']['goal_q']
    proof,plan = cycle['proof'],cycle['approach']
    return (.5,proof['end_q'],0.,proof['q'],plan['goal_q'],plan['start_q'])[i-2]


def withdrawal(veto,d):
    final = d['fifth']
    check(final['accepted'] and final['verdict']==vars(veto.last) and veto.last.status=='TARGET_CERT'
          and veto.last.prefix==9 and veto.last.closures==4 and list(veto.last.token)==[4,37]
          and work(d,3)==final['work'] and final['stamp']==d[tags(3)[-1]]['stamp']
          and final['narrow']['result']['candidate'] is True,'no terminal permission')
    veto.take('withdraw')
    ready = d['observations']['reference']
    check(ready['consumed'] and ready['jaws']==[0.,0.] and ready['steps']==128,'missing initial ready pose')
    return geo.array(ready['q'],(6,)).tolist()
