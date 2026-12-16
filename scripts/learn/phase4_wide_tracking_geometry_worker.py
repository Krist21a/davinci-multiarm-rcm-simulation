"""Trace detector stations and foreground returns in the locked current-window comparison."""
from unittest.mock import patch
import numpy as np

import phase4_wide_tracking_worker as original

OBSERVED = original.observed
VETO = 'flush_or_foreground_veto'


def geometry(call,reader,decoded,record,result):
    xy,vis,_,_,off,mask,_,_ = decoded
    valid = record['valid']
    out = dict(geometry_mm=result['mm'],valid=valid.tolist(),
               lifted=[v.tolist() if ok else None for v,ok in zip(record['lifted'],valid,strict=True)],
               lips=(xy[:2]+off+[384,224]).tolist(),apex=(xy[2]+off+[384,224]).tolist())
    if result['mm'] is not None or result['reason']==VETO:
        (apex,reason),w = call(reader._aperture,(xy,vis),np.where(mask==5,6,mask),record['depth'],record['K'])
        assert (apex is None)==(result['mm'] is None) and reason==result['reason']
        levels = np.asarray(w['levels'],float)
        uv = w['local']
        z = w['ds']
        assert z.shape==(len(uv),) and levels.shape==(2,) and np.isfinite(levels).all()
        out.update(levels=levels.tolist(),pixels=(uv+off).tolist(),returns=z.tolist())
    return out


def observed(call,net,mode,frame,s,token,args):
    details = []
    def capture(method,decoded,depth,k):
        result,loc = call(method,decoded,depth,k)
        details.append(geometry(call,args[1],decoded,loc,result))
        return result,loc
    x,row = OBSERVED(capture,net,mode,frame,s,token,args)
    assert len(details)==1 and mode==('native' if token is None else 'current')
    return x,dict(row=row,geometry=details[0],event=row['event'])


if __name__=='__main__':
    with patch.multiple(original,MODES=('current',),observed=observed):
        original.main()
