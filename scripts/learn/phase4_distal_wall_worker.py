"""One visible terminal wall, each globally supported native optical field."""
from unittest.mock import patch
import phase4_distal_field_worker as field
from phase4_distal_field_worker import track,source,grid

OBSERVE = source.study.observed
SETTINGS = ((.5,'p33'),(.55,'p10'),(.55,'p33'),(.6,'p10'),(.6,'p33'),
            (.7,'p00'),(.7,'p11'),(.7,'p30'),(.7,'p33'),(.85,'p00'),(.85,'p23'),(.85,'p31'),
            (1.,'p00'),(1.,'p13'),(1.,'p23'),(1.,'p30'),(1.,'p31'))


def compare(call,net,mode,frame,s,token,args):
    if token is None:
        return OBSERVE(call,net,mode,frame,s,token,args)
    def traced(method,decoded,depth,k):
        result,loc = call(method,decoded,depth,k)
        shift = decoded[4]
        def serial(arr):
            return [(row+shift).tolist() if good else None for row,good in zip(arr,loc['valid'],strict=True)]
        trace.append(dict(stations=serial(loc['uv']),apex=(decoded[0][2]+shift).tolist()))
        return result,loc
    with patch.object(track.optics,'response',grid.NATIVE):
        trace = []
        rows = [OBSERVE(traced,net,m,frame,(g,.20),token,args)[1] for g,m in SETTINGS]
        return None,[dict(row,**x) for row,x in zip(rows,trace,strict=True)]


if __name__=='__main__':
    with patch.object(source.study,'observed',compare):
        source.main()
