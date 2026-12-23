"""Compare observed material axes for the same closed, remote, two-frame placement."""
import numpy as np

import phase4_chain_direction as direction
from phase4_chain_direction import check,path,control

MODES = ('latest','pair','anchored')


def orient(views,reference,mode):
    check(mode in MODES and len(views)==2 and views[0]['digest']!=views[1]['digest'],
          'unknown strategy or repeated reading')
    a,b = views
    spread = max(path.direction_error(a[k],b[k]) for k in ('u','v'))
    check(spread<=2.,'slit or axis changed')
    if mode=='latest':
        return b['u'],b['v'],dict(spread_deg=spread)
    if mode=='pair':
        u,v,_ = control.consensus(views)
        return u,v,dict(spread_deg=spread)
    _,errors = direction.estimate(views,reference)
    check(max(errors['raw_deg'])<=2.,'different uncut orientation')
    u,v,_ = control.consensus((*views,dict(u=reference['axes'][0],v=reference['axes'][1])))
    return u,v,errors


def candidate(frames,rows,station,reference,model,limits,base,mode):
    """No motion. Only modify orientation on an already valid two-view proposal."""
    if base is None:
        return dict(eligible=False,reason='no paired proposal')
    check(base==path.approach(frames,rows,station,model,limits) and base['prefix']==5
          and base['repeat_mm']<=.40 and base['digests']==[r['digest'] for r in rows],
          'different baseline')
    views = path.pair(frames,rows,station,model,'remote')
    b = views[-1]
    if mode=='anchored':
        check(reference['stamp']<rows[0]['stamp'] and reference['sensor']==base['sensor']
              and reference['digest'] not in base['digests'],'stale reference')
    try:
        u,v,report = orient(views,reference,mode)
        original = path.stage.previous
        # The requested endpoint is still exactly one millimetre behind the newest slit.
        # Only the rotation fitted by the original bisector solve is allowed to vary.
        target = b['front']-.001*b['v']
        if mode=='latest':
            goal = np.asarray(base['goal_q'])
        else:
            goal,_ = original.approach(model,limits,b['q'],target+.001*v,u,v)
        margins = path.common_start(views,model,limits,goal,13.)
        pose = model.pose(goal)
        check(np.linalg.norm(pose[:,3]-target)<path.geo.POSITION_M and 0.<margins['travel_mm']<13.,
              'changed goal or travel')
        return dict(margins,eligible=True,goal=goal.tolist(),target=target.tolist(),
                    u=u.tolist(),v=v.tolist(),angles=report)
    except (ArithmeticError,ValueError,np.linalg.LinAlgError) as exc:
        return dict(eligible=False,reason=str(exc))
