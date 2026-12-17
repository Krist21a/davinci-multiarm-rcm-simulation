"""Record only the measured geometry of the existing wide post-bite decision."""
import sys
from unittest.mock import patch

import numpy as np

from phase4_surface_reference_worker import Surface,transport


class Trace(Surface):
    def decide(self,obj,rgb,z):
        if obj.get('state')!='READ' or obj.get('reference') is not False or obj['K'][3]!=.20:
            return super().decide(obj,rgb,z)
        reader = self.optics.slit_reader
        native,project = reader.read_geometry,reader.project
        calls = []
        def geometry(decoded,*args,**kwargs):
            xy,_,_,before,now,*_ = decoded
            def capture(target,ids,uv,centres,supported,scale,apex=None):
                measured = project(target,ids,uv,centres,supported,scale,apex)
                if apex is not None:
                    assert np.array_equal(target,xy[:2].mean(0)) and measured is not None
                    calls.append(dict(origin=now.tolist(),previous=before.tolist(),lips=(xy[:2]+now).tolist(),
                                      target=(target+now).tolist(),apex=(apex+now).tolist(),
                                      stations=ids.tolist(),uv=(uv[ids]+now).tolist(),depth=centres[ids,2].tolist(),
                                      mm=float(measured[1]),lateral=float(measured[0])))
                return measured
            with patch.object(reader,'project',capture):
                return native(decoded,*args,**kwargs)
        with patch.object(reader,'read_geometry',geometry):
            reply = super().decide(obj,rgb,z)
        return dict(reply,trace=calls)


if __name__=='__main__':
    with patch.object(transport.frozen,'Adapter',Trace):
        transport.main(sys.argv[1])
