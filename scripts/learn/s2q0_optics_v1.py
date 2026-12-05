"""Read-only endpoint diagnostics. Delegate all decisions to the frozen P1e worker."""
from types import FunctionType
import numpy as np
import s2o1_local_optics_v1_5 as old
import s2o1_local_regions_v1_5 as region


def measure(before,now,prev,cur,k,aperture,paired_banks):
    result=region.measure(before,now,prev,cur,k,aperture,paired_banks)
    diag=dict(heat_candidate_crop_xy=None,depth7=None,depth9=None,common=None)
    xy,vis=cur[:2];off=cur[4]
    if vis[:2].all() and np.isfinite(xy[:2]).all():
        center=xy[:2].mean(0)+off
        diag['heat_candidate_crop_xy']=center.tolist()
        uv=region.points(center)
        if region.inside(uv,now[1].shape) and region.inside(uv,before[1].shape):
            a=region.sample(before[1],uv)>0;b=region.sample(now[1],uv)>0
            diag.update(depth7=int(a.sum()),depth9=int(b.sum()),common=int((a&b).sum()))
    return dict(result,diagnostic=diag)


main=FunctionType(old.main.__code__,dict(old.main.__globals__,measure=measure),old.main.__name__)
if __name__=='__main__':main()
