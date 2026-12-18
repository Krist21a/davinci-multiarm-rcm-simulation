"""One native optical read with paired reprojection, no machine or damage input."""
from unittest.mock import patch
import numpy as np

import phase4_endpoint_wall_worker as source
import phase4_bank_projection as projection


def compare(call,net,mode,frame,s,token,args):
    if token is None:
        return source.study.ORIGINAL(call,net,mode,frame,s,token,args)
    _,reader,_,scale,bundle = args
    evidence = {}
    def measure(method,decoded,depth,k):
        raw,loc = call(method,decoded,depth,k)
        def describe(record):
            obs = scale.observation(record,None)
            cert = scale.issue(obs,bundle['head'],bundle['q_single'])
            return dict(mm=obs['mm'],**cert)
        try:
            front = projection.aperture.locate(*frame)
            evidence['front'] = front
            projection.verify(raw,reader,method,decoded,depth,k,front,describe,evidence)
        except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            evidence.update(accepted=False,reason=str(exc))
        else:
            evidence.update(accepted=True)
        return raw,loc
    with patch.object(source.study.track.optics,'response',source.study.grid.NATIVE):
        _,result = source.study.ORIGINAL(measure,net,'p00',frame,(.85,.20),token,args)
    return None,dict(result,proof=evidence)


if __name__=='__main__':
    with patch.object(source.study,'observed',compare):
        source.main()
