"""Single pre-registered horizontal lattice for intact READ references only."""
import sys
from unittest.mock import patch

from phase4_wide_confirm_worker import Candidate,transport
from phase4_wide_stride_worker import shift


def horizontal(value):
    if value.shape!=(2,2) or not bool((value[0]==value[1]).all()):
        raise ValueError('expected two copies of the reference')
    anchor = value.clone() if hasattr(value,'clone') else value.copy()
    anchor[:,0] += shift(anchor[:,0],3)
    if not bool(((anchor>=0)&(anchor<=384)).all()):
        raise ValueError('tile outside sensor')
    return anchor


class Horizontal(Candidate):
    def _slit_forward_only(self,rc,zc,k,obj,state):
        if state!='READ' or not obj['reference'] or obj['K'][3]!=.30:
            return super()._slit_forward_only(rc,zc,k,obj,state)
        module = sys.modules[type(self.slit).__module__]
        assert module.__name__=='s2u3b_slit_net_v5'
        initial = module.origin
        def registered(logits,size):
            assert size==128
            return horizontal(initial(logits,size))
        with patch.object(module,'origin',registered):
            return super()._slit_forward_only(rc,zc,k,obj,state)


if __name__=='__main__':
    with patch.object(transport.frozen,'Adapter',Horizontal):
        transport.main(sys.argv[1])
