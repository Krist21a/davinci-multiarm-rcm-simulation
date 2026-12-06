import sys
from types import FunctionType,SimpleNamespace

import numpy as np

import s2q3_read_adapter_v1 as parent

class Adapter(parent.Adapter):
    def decide(self,obj,rgb,z):
        self.tap.clear();self.pred=None
        reply=parent.live.OpticalWorker.decide(self,obj,rgb,z);score=None;reason='no_current_forward';center=None
        if self.pred is not None:
            rc,zc,k,p=self.pred;reader=self.optics.slit_reader
            assert len(self.tap)==1
            activation=self.tap[0]
            def forward(*_):
                assert not self.tap;self.tap.append(activation);return None,p
            wrapper=SimpleNamespace(forward=forward,decode=reader.decode,_aperture=reader._aperture)
            with self.torch.inference_mode():
                feature,reason=parent.optical.describe((rc,zc),k,wrapper,self.slit,self.tap)
                if feature is not None:
                    x,uv=feature;center=np.asarray(uv).tolist();score=float(parent.head.sigmoid(parent.head.logits(x[None],self.model))[0]);assert np.isfinite(score)
        reply.update(partial_score=score,head_reason=reason,center=center);self.tap.clear();self.pred=None
        return reply

serve=FunctionType(parent.serve.__code__,dict(parent.serve.__globals__,Adapter=Adapter),'serve')
if __name__=='__main__':serve(sys.argv[1])
