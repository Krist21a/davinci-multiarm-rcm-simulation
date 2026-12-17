"""Estimate lateral centring before opening. Candidate directions and tip positions are optical."""
from copy import deepcopy

import numpy as np

import phase4_chain_direction as local
from phase4_chain_direction import chain,control,path,check,geo,distance

MODES = ('original','registered','half','new_span','centre')


def prepare(d,n,station,model,limits,mode):
    check(n==2 and mode in MODES,'unknown study arm')
    # The current, executed closed placement and every received exposure stay unchanged.
    prior = local.prepare(d,n,station,model,limits)
    if mode=='original':
        return prior
    cycle = d['cycles'][str(n)]
    candidate = cycle['near']['candidates'][-1]
    q = np.asarray(prior['q'])
    old_end = np.asarray(prior['end_q'])
    a,b = model.pose(q),model.pose(old_end)
    u,v = np.asarray(prior['axes'])[:2]
    pitch = np.mean([cycle['images'][key]['result']['landmark']['pitch_mm'] for key in chain.tags(n)[:2]])
    arm = .5*(6.5*pitch-.10)
    amount = {'registered':.30*7.,'half':.5*arm,'new_span':pitch,'centre':0.}[mode]
    delta = candidate['shift_mm']*(1.-amount/arm)
    check(0.<delta<.30,'unexpected blade offset')
    target = b[:,3]-.001*delta*u
    # A lateral correction cannot increase the planned forward or total travel.
    step = target-a[:,3]
    length = np.linalg.norm(step)
    shortened = max(0.,length-.001998)
    target -= shortened*step/length
    end = path.stage.kinematics.solve(model,limits,q,target,b[:,0],b[:,2])
    pose = model.pose(end)
    check(shortened<=.00005 and distance(target,pose[:,3])<=.01 and
          (pose[:,3]-a[:,3])@v>0. and (pose[:,3]-b[:,3])@v<=2.e-6 and
          distance(pose[:,3],b[:,3])<=.30,'changed travel or heading')
    adjusted = deepcopy(candidate)
    adjusted.update(hypothetical_q=end.tolist(),travel_mm=distance(a[:,3],pose[:,3]),
                    target_m=target.tolist(),shift_mm=float(candidate['shift_mm']-delta))
    for obs in chain.path.pair([cycle['images'][k] for k in chain.tags(n)[:2]],
                               [d[k] for k in chain.tags(n)[:2]],station,model,'near'):
        check(distance(pose[:,3],obs['target'])<=.40 and
              chain.adjustment.orientation(dict(axes=[obs['u'],obs['v']]),obs['front'],model,a,pose)['ok'],
              'changed near direction or aim')
    # Re-evaluate the proposed endpoint against both staged frames with the original pose gates.
    inputs = dict(d,cycles=dict(d['cycles']))
    item = inputs['cycles'][str(n)] = dict(cycle,near=dict(cycle['near']))
    item['near']['candidates'] = [cycle['near']['candidates'][0],adjusted]
    proof = local.prepare(inputs,n,station,model,limits)
    return dict(proof,centering=dict(mode=mode,reduction_mm=float(delta),setback_mm=float(1000.*shortened),
                                    old_end_q=prior['end_q'],shift_mm=adjusted['shift_mm']))
