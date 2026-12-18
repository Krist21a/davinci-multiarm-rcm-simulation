"""Check sensitivity to each camera/arm pose, grouping correlated exposures together."""
import numpy as np

import phase4_wall_consensus as previous
from phase4_wall_consensus import visible,control,check,direction_error


def estimate(plan,obs,ref,shots):
    # The prior check already holds out the parked pair and checks all six together.
    result = previous.estimate(plan,obs,ref,shots)
    local = [dict(o,v=np.array(m['axis'])) for o,m in zip(obs,shots,strict=True)]
    parked = [{k:np.asarray(x[k]) for k in ('u','v')} for x in plan['views']]
    # Leave out each of the two near poses in turn. Keep the pair together because
    # a pose-dependent occlusion is shared by consecutive images at the same pose.
    for pair in (local[:2],local[2:]):
        axes = control.consensus(parked+pair)
        drift = max(direction_error(a,b) for a,b in zip(axes[:2],ref['axes'][:2],strict=True))
        check(drift<=2.,'direction depends on one pose')
    return result
