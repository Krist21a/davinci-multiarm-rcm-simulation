"""One frozen decode per optical ablation. No access to the narrow image or material state."""
from unittest.mock import patch

import numpy as np

import phase4_return_foreground_worker as original
from phase4_return_foreground_worker import projection,source
import phase4_rim_transfer as transfer


def compare(call,net,mode,frame,s,token,args):
    if token is None:
        return source.study.ORIGINAL(call,net,mode,frame,s,token,args)
    _,reader,_,scale,bundle = args
    rows = []
    front = projection.aperture.locate(*frame)
    departure = transfer.route(front['banks'])
    def measure(method,decoded,depth,k):
        raw,loc = call(method,decoded,depth,k)
        a = original.trace_aperture(call,reader,decoded,loc,raw)
        def describe(record):
            obs = scale.observation(record,None)
            return dict(mm=obs['mm'],**scale.issue(obs,bundle['head'],bundle['q_single']))
        def attempt(verify):
            evidence = {}
            try:
                verify(raw,reader,method,decoded,depth,k,front,describe,evidence)
            except (ValueError,ArithmeticError,np.linalg.LinAlgError):
                accepted = False
            else:
                accepted = True
            return dict(evidence,accepted=accepted)
        direct = attempt(projection.verify)
        rim = attempt(transfer.verify)
        assert direct.get('original')==rim.get('original') or 'original' not in rim
        rows.append(dict(aperture=a,mm=raw['mm'],direct=direct,rim=rim))
        return raw,loc
    with patch.object(source.study.track.optics,'response',source.study.grid.NATIVE):
        for i,(gain,far,phase,_) in enumerate((transfer.BASE,transfer.FIELD)):
            _,event = source.study.ORIGINAL(measure,net,phase,frame,(gain,far),token,args)
            assert event['event']['setting']==[gain,far] and len(rows)==i+1
    return None,dict(front=front,departure=departure,rows=rows)


if __name__=='__main__':
    with patch.object(source.study,'observed',compare):
        source.main()
