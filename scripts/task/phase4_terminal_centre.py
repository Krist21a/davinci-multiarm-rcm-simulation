"""Compare the optical lever of the final two rows with the original nine-row lever."""
import numpy as np

import phase4_chain_visible as visible
from phase4_chain_centring import chain,path,check,distance

MODES = ('original','midpoint','local_fraction','unshifted')


def prepare(d,n,station,model,limits,mode):
    check(n==3 and mode in MODES,'unexpected terminal study')
    prior = visible.prepare(d,n,station,model,limits)
    if mode=='original':
        return prior
    cycle = d['cycles']['3']
    proposed = cycle['near']['candidates'][-1]
    keys = chain.tags(n)[:4]
    views = [o for i in (0,2) for o in path.pair(
        [cycle['images'][k] for k in keys[i:i+2]],[d[k] for k in keys[i:i+2]],station,model,'near')]
    check(all(o['prefix']==7 for o in views),'wrong final segment')
    # The earlier lever was 0.25 x 9 mm. Recalculate on the two as yet uncut rows.
    span = 2.*float(np.median([o['pitch'] for o in views]))
    arm = span*dict(midpoint=.5,local_fraction=.25,unshifted=0.)[mode]
    delta = proposed['shift_mm']*(1.-arm/2.25)
    check(0.<delta<.30,'unknown blade offset')
    q = np.asarray(prior['q'])
    a,b = (model.pose(np.asarray(prior[k])) for k in ('q','end_q'))
    u,v = np.asarray(prior['axes'])[:2]
    ray = b[:,3]-a[:,3]-.001*delta*u
    # Use the old travel as an upper bound. Preserve the measured closed pose and direction.
    length = np.linalg.norm(ray)
    ray *= min(1.,.001*prior['travel_mm']/length)
    target = a[:,3]+ray
    end = path.stage.kinematics.solve(model,limits,q,target,b[:,0],b[:,2])
    pose = model.pose(end)
    travel = distance(a[:,3],pose[:,3])
    check(.2<=travel<=min(2.,prior['travel_mm']+1.e-5)
          and distance(target,pose[:,3])<=.01 and distance(pose[:,3],b[:,3])<=.30
          and (pose[:,3]-b[:,3])@v<=2.e-6 and (pose[:,3]-a[:,3])@v>0.,'invalid new endpoint')
    for obs in views:
        check(distance(pose[:,3],obs['target'])<=.40 and
              chain.adjustment.orientation(dict(axes=[obs['u'],obs['v']]),obs['front'],model,a,pose)['ok'],
              'image disagrees with new endpoint')
    changed = dict(proposed,hypothetical_q=end.tolist(),travel_mm=travel,target_m=target.tolist(),
                   shift_mm=proposed['shift_mm']-delta)
    near = dict(cycle['near'],candidates=[cycle['near']['candidates'][0],changed])
    current = dict(d,cycles={**d['cycles'],'3':dict(cycle,near=near)})
    proof = visible.prepare(current,n,station,model,limits)
    return dict(proof,centring=dict(mode=mode,span_mm=span,reduction_mm=delta,shift_mm=changed['shift_mm'],
                                      old_end_q=prior['end_q']))
