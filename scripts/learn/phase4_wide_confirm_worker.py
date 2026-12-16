"""Optical-only development adapter. Leave all reference, certificate and veto logic in the original."""
import sys
from unittest.mock import patch

import phase4_wide_window_worker as transport
from phase4_wide_stride_worker import aligned


class Candidate(transport.frozen.Adapter):
    def _slit_forward_only(self,rc,zc,k,obj,state):
        if state!='READ' or obj['reference'] or obj['K'][3]!=.20:
            return super()._slit_forward_only(rc,zc,k,obj,state)
        module = sys.modules[type(self.slit).__module__]
        assert module.__name__=='s2u3b_slit_net_v5'
        initial = module.origin
        def registered(logits,size):
            assert size==128
            return aligned(initial(logits,size),'p11')
        with patch.object(module,'origin',registered):
            return super()._slit_forward_only(rc,zc,k,obj,state)


if __name__=='__main__':
    with patch.object(transport.frozen,'Adapter',Candidate):
        transport.main(sys.argv[1])
