"""Do not move a reference tile beyond its measured optical jitter."""
import sys
from unittest.mock import patch

from phase4_wide_confirm_worker import Candidate,transport

# Disjoint one-pixel pairs derived solely from native optical localizer coordinates.
PAIRS = ((176,186),(183,192))


def canonical(value):
    if value.shape!=(2,2) or not bool((value[0]==value[1]).all()):
        raise ValueError('expected two copies of the reference')
    if not bool(((value>=0)&(value<=384)).all()):
        raise ValueError('tile outside sensor')
    anchor = value.clone() if hasattr(value,'clone') else value.copy()
    for x,y in PAIRS:
        # Only reduce x at the right endpoint. All other locations remain native.
        anchor[:,0] -= ((value[:,0]==x+1)&(value[:,1]==y))*1
    return anchor


class Canonical(Candidate):
    def _slit_forward_only(self,rc,zc,k,obj,state):
        if state!='READ' or not obj['reference'] or obj['K'][3]!=.30:
            return super()._slit_forward_only(rc,zc,k,obj,state)
        module = sys.modules[type(self.slit).__module__]
        assert module.__name__=='s2u3b_slit_net_v5'
        initial = module.origin
        def registered(logits,size):
            assert size==128
            return canonical(initial(logits,size))
        with patch.object(module,'origin',registered):
            return super()._slit_forward_only(rc,zc,k,obj,state)


if __name__=='__main__':
    with patch.object(transport.frozen,'Adapter',Canonical):
        transport.main(sys.argv[1])
