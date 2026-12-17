"""An optical field for the distal WORK range, with one frozen READ on a native shutter."""
import sys
from unittest.mock import patch

import phase4_vertical_tie_worker as lattice
from phase4_bank_review_worker import Observed,Inward,grid,bank,transport

ALIGN = lattice.aligned
SETTING = (.85,.20,'p00','fixed_face')


def distal(value,mode):
    if mode!='p11':
        raise ValueError('unexpected field')
    return ALIGN(value,SETTING[2])


class Endpoint(Observed):
    def observe_read(self,obj,rgb,z,start):
        if obj['reference'] or obj['K'][3]!=.30 or obj['epoch']!=4:
            return super().observe_read(obj,rgb,z,start)
        if obj['tick']!=37:
            raise ValueError('incorrect distal shutter')
        native = rgb[transport.window.REGION],z[transport.window.REGION]
        arrays = grid.NATIVE(*native,SETTING[:2])
        for a in arrays:
            a.flags.writeable = False
        request = dict(obj,K=[*obj['K'][:3],SETTING[1]])
        reader = self.optics.slit_reader
        original = reader.read_geometry
        evidence = {}

        def measure(decoded,depth,k,*,work,prior):
            if work or prior is not None or evidence:
                raise ValueError('unbound distal geometry')
            raw = original(decoded,depth,k,work=False,prior=None)
            evidence.update(setting=list(SETTING),network_mm=raw['mm'],reason=raw['reason'])
            # A missing aperture, discontinuity or unsupported original observation still vetoes.
            # The only interval issued by the adapter uses the actual measured surface position.
            if raw['mm'] is None or raw['optical'] is None or not raw['optical'].row10:
                raise ValueError('no distal support')
            front = bank.locate(*native)
            evidence['front'] = front
            return bank.project(original,decoded,depth,k,front['rays'][SETTING[3]],work=False,prior=None)

        images = tuple(transport.window.Rays(a) for a in arrays)
        with patch.object(reader,'read_geometry',measure),patch.object(lattice,'aligned',distal):
            result = Inward.observe_read(self,request,*images,start)
        return dict(result,distal=evidence)


if __name__=='__main__':
    with patch.object(transport.frozen,'Adapter',Endpoint):
        transport.main(sys.argv[1])
