"""Optical-only third-placement comparisons. No movement, recovery or authorization interface."""
import numpy as np

import phase4_slit_entrance as entrance
from phase4_reacquire_optics import adjustment,geo,fit,path,check,clearance,distance

METHODS = ('absolute','minimum','balanced')
RADIUS = .30


def ranking(model,base,ref,views,near,cloud,pixel):
    """Rank rigid translations by the poorer of the two observed ends and placement budgets."""
    u = ref['axes'][0]
    first,last = [model.pose(np.asarray(base[k])) for k in ('start_q','end_q')]
    triangles = entrance.sectors(last,model.blade_local())
    scale = .40
    # 0.01 mm is the existing IK position check. Do not fit the grid to failed cases.
    delta = np.arange(-40,41)*.01
    points = cloud[None,:,:]-delta[:,None,None]*u
    gap = entrance.distances(points.reshape(-1,3),triangles).reshape(len(delta),-1).min(1)-RADIUS
    candidates = []
    for j,shift in enumerate(delta):
        start,end = (x[:,3]+.001*shift*u for x in (first,last))
        budgets = [scale-distance(start,model.pose(near)[:,3])]
        budgets.extend(scale-distance(end,o['target']) for o in views)
        budgets.extend(scale-distance(start,o['front']-.001*np.asarray(o['v'])) for o in views)
        if min(budgets)>=0. and gap[j]>0.:
            candidates.append((float(shift),float(gap[j]),float(min(gap[j],*budgets))))
    minimum = sorted((x for x in candidates if x[1]>=pixel),key=lambda x:(abs(x[0]),-x[2]))
    balanced = sorted(candidates,key=lambda x:(-x[2],abs(x[0])))
    return dict(minimum=minimum,balanced=balanced)


def place(model,limits,base,ref,views,near,cloud,shift):
    u,v = geo.orthogonal(ref['axes'])[:2]
    original = [np.asarray(base[k]) for k in ('start_q','end_q')]
    poses = [model.pose(q) for q in original]
    targets = [p[:,3]+.001*shift*u for p in poses]
    if shift==0.:
        a,b = original
    else:
        a,b = [path.stage.kinematics.solve(model,limits,q,t,p[:,0],p[:,2])
               for q,t,p in zip(original,targets,poses,strict=True)]
    start,end = model.pose(a),model.pose(b)
    closed,travel = distance(model.pose(near)[:,3],start[:,3]),distance(start[:,3],end[:,3])
    check(closed<=.40 and .20<=travel<=2. and all(distance(t,x[:,3])<.01 for t,x in
          zip(targets,(start,end),strict=True)) and all(geo.in_limits(j,limits,3.) for j in
          (*np.linspace(near,a,16),*np.linspace(a,b,16))),'unconfirmed translation')
    front = np.mean([o['front'] for o in views],axis=0)
    free = min(clearance(model,model.pose(j),origin,axis) for j in np.linspace(near,a,16)
               for origin,axis in [(front,v),*((o['front'],o['v']) for o in views)])
    check(free>=.40,'insufficient approach clearance')
    proofs = []
    for o in views:
        check((end[:,3]-start[:,3])@o['v']>0. and distance(end[:,3],o['target'])<=.40,
              'unconfirmed movement')
        for axes in (ref['axes'],*([z['u'],z['v']] for z in views)):
            proof = adjustment.orientation(dict(axes=axes),o['front'],model,start,end)
            check(proof['ok'],'unconfirmed alignment')
            proofs.append(proof)
    predicted = entrance.distances(cloud,entrance.sectors(end,model.blade_local())).reshape(2,2,3)
    return dict(start_q=a.tolist(),end_q=b.tolist(),shift_mm=shift,closed_mm=closed,travel_mm=travel,
                clearance_mm=free,max_end_mm=max(distance(end[:,3],q['target']) for q in views),
                max_start_mm=max(p['start']['error_mm'] for p in proofs),
                hinge_deg=max(t['hinge_deg'] for p in proofs for t in p['angles']),
                gaps_mm=(predicted.min(axis=(0,2))-RADIUS).tolist(),authority=False)


def propose(pair,observations,station,model,limits):
    g = pair['geometry']
    ids = [x['digest'] for x in observations]
    check(len(set(ids))==len(ids)==2 and ids==g['images']==[x['record']['digest'] for x in pair['shots']]
          and not g['authority'] and all(not x['authority'] for x in observations),'stale observations')
    row = dict(ids=ids,normal=pair['normal'],plans={},denied={},authority=False)
    if 'absolute' not in g['plans'] or any(x['missing'] for x in observations):
        row['denied'] = dict.fromkeys(METHODS,'missing original geometry or wall')
        return row
    base = g['plans']['absolute']
    check(not base['authority'] and base['digests']==g['approach']['digests']==ids
          and g['approach']['prefix']==5 and g['approach']['repeat_mm']<=.40,'wrong original plan')
    ref = adjustment.reference.reference(pair['anchor'],station)
    views = path.pair([s['observation'] for s in pair['shots']],[s['record'] for s in pair['shots']],
                      station,model,'remote')
    check([v['digest'] for v in views]==ids and all(v['prefix']==5 for v in views),'invalid chart')
    cloud = entrance.world(observations,station).reshape(-1,3)
    near = geo.array(g['approach']['goal_q'],(6,))
    row['pixel_mm'] = max(s['xyz_mm']['contour'][2] for o in observations
                          for s in o['sides'].values())/entrance.F
    row['plans']['absolute'] = place(model,limits,base,ref,views,near,cloud,0.)
    order = ranking(model,base,ref,views,near,cloud,row['pixel_mm'])
    for m,candidates in order.items():
        for shift,gap,margin in candidates:
            try:
                result = place(model,limits,base,ref,views,near,cloud,shift)
            except ValueError:
                continue
            if min(result['gaps_mm'])>=(row['pixel_mm'] if m=='minimum' else 0.):
                row['plans'][m] = result
                break
        else:
            row['denied'][m] = 'no supported translation'
    return row
