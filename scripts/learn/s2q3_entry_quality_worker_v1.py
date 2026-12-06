"""Expose operands at the last four predicates of the actual frozen plane fit."""
import sys
from types import FunctionType

import numpy as np

import s2q3_entry_worker_v1 as parent


def inspect(reader,planes,decoded,z,k):
    banks={}
    def trace(frame,event,arg):
        if frame.f_code is not planes._station_depth.__code__:return None
        caller=frame.f_back
        if caller.f_code is not planes.planes_with_quality.__code__ or caller.f_locals['i']!=0:return None
        if event=='return':
            l=frame.f_locals;b=int(caller.f_locals['bank'])
            assert b not in banks and 'value' in l and 'res' in l
            fit=l['value'];med=l['med'];res=l['res'];keep=l['keep'];u=l['u']
            mad=lambda v:float(np.median(abs(v-np.median(v))))
            all_res=mad(res);kept_res=mad(res[keep])
            within=int(np.sum(keep&(abs(res)<=.003)))
            tests=dict(center_offset=bool(abs(fit-med)>.003),all_residual=all_res>.0015,
                kept_residual=kept_res>.0015,support=within<5)
            assert (arg is None)==any(tests.values())
            banks[b]=dict(fitted_mm=1000*float(fit),sample_median_mm=1000*float(med),center_minus_median_mm=1000*float(fit-med),
                all_residual_mad_mm=1000*all_res,kept_residual_mad_mm=1000*kept_res,within_3mm=within,
                n=len(res),kept=int(keep.sum()),failed=tests,nearest_kept_px=float(np.min(np.linalg.norm(u[keep],axis=1))),
                kept_centroid_offset_px=np.mean(u[keep],axis=0).tolist(),
                kept_xy_bounds_px=np.array([u[keep].min(axis=0),u[keep].max(axis=0)]).tolist())
        return trace
    assert sys.gettrace() is None
    try:
        sys.settrace(trace);g=reader.read_geometry(decoded,z,k,work=False,prior=None)
    finally:sys.settrace(None)
    assert set(banks)=={0,1}
    return dict(uncut=bool(g['uncut']),reason=g['reason'],banks=[banks[0],banks[1]])


main=FunctionType(parent.main.__code__,dict(parent.main.__globals__,inspect=inspect),'main')


if __name__=='__main__':main()
