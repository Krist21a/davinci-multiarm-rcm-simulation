"""Score the direct ray of the observed material wall with a single frozen detector pass."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vision'))
import phase4_bank_frontier as bank
import phase4_wide_color_stride_worker as grid

track = grid.track
ORIGINAL = track.observed
SETTING = (.41,.41,.37)


def observed(call,net,mode,frame,s,token,args):
    if token is None:
        return ORIGINAL(call,net,mode,frame,s,token,args)
    info = dict(front=None,results={})
    def measure(method,decoded,depth,k):
        geometry,loc = call(method,decoded,depth,k)
        xy,_,_,_,off,*_ = decoded
        info['lips'] = (xy[:2]+off).tolist()
        _,reader,model,scale,bundle = args
        try:
            surface = bank.locate(*frame)
        except (bank.Unreadable,np.linalg.LinAlgError):
            return geometry,loc
        info['front'] = surface
        for key,point in surface['rays'].items():
            try:
                fresh = bank.project(method,decoded,depth,k,point)
            except bank.Unreadable:
                info['results'][key] = None
                continue
            result = scale.observation(fresh,None)
            cert = scale.issue(result,bundle['head'],bundle['q_single'])
            info['results'][key] = dict(mm=result['mm'],**cert)
        return geometry,loc
    out,record = ORIGINAL(measure,net,mode,frame,s,token,args)
    return out,dict(record,**info)


if __name__=='__main__':
    from phase4_vertical_tie_worker import aligned
    with (patch.multiple(track,REFS=(grid.stride.REFERENCE,),MODES=(grid.PHASE,),MEASURE=(SETTING,),
                         select=aligned,observed=observed),patch.object(track.optics,'response',grid.response)):
        track.main()
