"""Mechanical fixture only. Bound accumulated corrections inside one forward stroke."""
import numpy as np

from phase4_stroke_clock import check


def measure(nodes,v):
    return .5*(nodes[6,11]+nodes[7,12])-.0001*v


def adjust(first,previous,observation,v,total):
    check(all(x.shape==(3,) and np.isfinite(x).all() for x in (first,previous,observation,v))
          and abs(np.linalg.norm(v)-1.)<1e-8 and 0<=total<=.00015,'invalid fixture sample')
    delta = observation-previous
    error = float(np.linalg.norm(delta))
    check(error<.00005,'stale third-stroke sample')
    step = delta/max(1.,error/.0000125)
    target = previous+step
    total += float(np.linalg.norm(step))
    start = first-.00190*v
    check(total<=.00015 and np.linalg.norm(target-first)<=.00010
          and (target-start)@v>0 and np.linalg.norm(target-start)<=.002+1e-12,'exhausted stroke reserve')
    return target,total


def reconstruct(g,v):
    """Independent check of the proposed commands from the 34 recorded states."""
    check(g.shape==(34,14,24,3) and np.isfinite(g).all() and abs(np.linalg.norm(v)-1.)<1e-8,
          'wrong approach window')
    pts = (g[:,6,11]+g[:,7,12])/2.-v*.0001
    goal = pts[0]
    start = goal-.0019*v
    gap,changes,proposals = [],[],[]
    for k,p in enumerate(pts):
        separation = float(np.linalg.norm(p-goal))
        gap.append(separation*1e6)
        check(separation<.00005,'stale third-stroke target')
        if k in range(2,29,2):
            ratio = min(1.,.0000125/max(separation,1e-15))
            new = goal+ratio*(p-goal)
            changes.append(float(np.linalg.norm(new-goal)*1e6))
            check(changes[-1]<=12.5+1e-6 and sum(changes)<=150.+1e-6
                  and np.linalg.norm(new-pts[0])<=.00010+1e-12 and np.linalg.norm(new-start)<=.002+1e-12
                  and (new-start)@v>0,'reconstructed command outside reserve')
            goal = new
            proposals.append(goal.tolist())
    return dict(max_gap_um=max(gap),residual_um=gap[-1],adjustment_um=changes,
                original_um=float(np.linalg.norm(pts[0]-pts[-1])*1e6),
                travel_mm=float(np.linalg.norm(goal-start)*1e3)),start,proposals
