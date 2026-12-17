"""Development tap on the proposed tied lattice. No feedback to the detector."""
import sys
from unittest.mock import patch

import phase4_vertical_tie_worker as candidate
from phase4_vertical_tie_worker import Vertical,transport,aligned


class Trace(Vertical):
    def decide(self,obj,rgb,z):
        if obj.get('state')!='READ' or obj.get('reference') is not False or obj['K'][3]!=.20:
            return super().decide(obj,rgb,z)
        geometry = []
        def tap(value,mode):
            selected = aligned(value,mode)
            geometry.append(dict(raw=value[1].tolist(),chosen=selected[1].tolist()))
            return selected
        with patch.object(candidate,'aligned',tap):
            reply = super().decide(obj,rgb,z)
        return dict(reply,lattice=geometry)


if __name__=='__main__':
    with patch.object(transport.frozen,'Adapter',Trace):
        transport.main(sys.argv[1])
