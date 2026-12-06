"""Export actual noisy-frame row-zero fit support, without receiving native depth."""
import sys
from types import FunctionType

import numpy as np

import s2q3_entry_worker_v1 as parent


def inspect(reader,planes,decoded,z,k):
    banks={};origin=np.asarray(decoded[4])+[384,224]
    def trace(frame,event,arg):
        if frame.f_code is not planes._station_depth.__code__:return None
        f=frame.f_back
        if f.f_code is not planes.planes_with_quality.__code__ or f.f_locals['i']!=0:return None
        if event=='return':
            l=frame.f_locals;c=f.f_locals;u=l['u'];xy=u+c['p']+origin
            # u is a relative offset from a subpixel float32 location.
            assert np.max(abs(xy-np.rint(xy)))<1e-5 and len(u)==len(l['d'])
            banks[c['bank']]=dict(xy=np.rint(xy).astype(int).tolist(),u=u.tolist(),kept=l['keep'].tolist(),
                depth=l['d'].tolist(),fit=float(l['value']),passed=arg is not None)
        return trace
    assert sys.gettrace() is None
    try:
        sys.settrace(trace);g=reader.read_geometry(decoded,z,k,work=False,prior=None)
    finally:sys.settrace(None)
    return dict(uncut=bool(g['uncut']),banks=[banks[i] for i in (0,1)])


main=FunctionType(parent.main.__code__,dict(parent.main.__globals__,inspect=inspect),'main')


if __name__=='__main__':main()
