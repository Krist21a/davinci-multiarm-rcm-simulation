"""Fixed mechanical fixture only. Track a moving anchor within the stroke ball."""
import numpy as np


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def track(first, previous, current, v):
    check(all(x.shape==(3,) and np.isfinite(x).all() for x in (first,previous,current,v))
          and abs(np.linalg.norm(v)-1.)<1e-8,'invalid tracking coordinates')
    start = first-.002*v
    gap = float(np.linalg.norm(current-previous))
    check(gap<.00005 and np.linalg.norm(previous-start)<=.002+1e-12,'expired anchor')
    proposal = previous+(current-previous)*min(1.,.0000125/max(1e-15,gap))
    delta = proposal-start
    goal = start+delta*min(1.,.002/max(1e-15,np.linalg.norm(delta)))
    change = float(np.linalg.norm(goal-previous))
    travel = float(np.linalg.norm(goal-start))
    check(change<=.0000125+1e-12 and travel<=.002+1e-12 and (goal-start)@v>0
          and np.linalg.norm(goal-current)<=gap+1e-12,'unbounded update')
    return goal,dict(observed=current.tolist(),corrected=goal.tolist(),pre_um=gap*1e6,
                     adjust_um=change*1e6,step_mm=travel*1000)


def replay(nodes,v):
    """Diagnostic only, from the 34 states for indices 444 through 477."""
    check(nodes.shape==(34,14,24,3) and np.isfinite(nodes).all(),'missing third-stroke states')
    points = .5*(nodes[:,6,11]+nodes[:,7,12])-.0001*v
    initial = target = points[0]
    gaps,steps = [],[]
    for k,point in enumerate(points):
        gaps.append(float(np.linalg.norm(point-target)*1e6))
        if k in (18,23,28):
            target,step = track(initial,target,point,v)
            steps.append(step)
    return dict(peak_um=max(gaps),original_um=float(np.linalg.norm(points[-1]-initial)*1e6),
                residual_um=gaps[-1],update_um=max(x['adjust_um'] for x in steps),
                step_mm=steps[-1]['step_mm'],all_fresh=max(gaps)<50.)
