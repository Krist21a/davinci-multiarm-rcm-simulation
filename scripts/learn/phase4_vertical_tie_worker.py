"""Keep the four-pixel lattice, resolving vertical half steps toward increasing image rows."""
import sys
from unittest.mock import patch

import phase4_wide_confirm_worker as current
from phase4_surface_reference_worker import Surface,transport
from phase4_wide_stride_worker import aligned as original


def aligned(value,mode):
    registered = original(value,mode)
    # Both endpoints have the same distance. Change neither the column nor any unique minimum.
    registered[:,1] += 4*((value[1,1]-registered[:,1])==2)
    if not bool(((registered>=0)&(registered<=384)).all()):
        raise ValueError('vertical tie outside the measured sensor')
    return registered


class Vertical(Surface):
    def _slit_forward_only(self,rc,zc,k,obj,state):
        if state!='READ' or obj['reference'] or obj['K'][3]!=.20:
            return super()._slit_forward_only(rc,zc,k,obj,state)
        with patch.object(current,'aligned',aligned):
            return super()._slit_forward_only(rc,zc,k,obj,state)


if __name__=='__main__':
    with patch.object(transport.frozen,'Adapter',Vertical):
        transport.main(sys.argv[1])
