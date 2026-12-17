"""Read a single native wide exposure using the observed wall and the original aperture veto."""
import sys
from unittest.mock import patch

from phase4_entry_raster_worker import Inward,transport
import phase4_wide_color_stride_worker as grid
import phase4_bank_frontier as bank


class Observed(Inward):
    def observe_read(self,obj,rgb,z,start):
        if obj['reference'] or obj['K'][3]!=.30:
            return super().observe_read(obj,rgb,z,start)
        # This optical channel takes an unmodified 300 mm depth window. The original neural
        # read still uses the same 200 mm subrange, color gains, reference and inference.
        native = rgb[transport.window.REGION],z[transport.window.REGION]
        arrays = grid.response(*native,(.41,.41,.37))
        for a in arrays:
            a.flags.writeable = False
        images = tuple(transport.window.Rays(a) for a in arrays)
        request = dict(obj,K=[*obj['K'][:3],.20])
        reader = self.optics.slit_reader
        original = reader.read_geometry
        evidence = {}

        def measure(decoded,depth,k,*,work,prior):
            if work or prior is not None or evidence:
                raise ValueError('expected a single wide projection')
            raw = original(decoded,depth,k,work=False,prior=None)
            def describe(record):
                obs = self.optics.scale.observation(record,None)
                cert = self.optics.scale.issue(obs,self.deployment['head'],self.deployment['q_single'])
                return dict(mm=obs['mm'],**cert)
            evidence['original'] = describe(raw)
            if evidence['original']['status']!='BELOW_CERT':
                raise ValueError('no original below-target reading')
            front = bank.locate(*native)
            evidence['front'] = front
            projection = bank.project(original,decoded,depth,k,front['rays']['mouth_middle'],work=False,prior=None)
            evidence['projected'] = describe(projection)
            if evidence['projected']['status']!='BELOW_CERT':
                raise ValueError('unconfirmed below-target reading')
            return projection

        with patch.object(reader,'read_geometry',measure):
            result = super().observe_read(request,*images,start)
        return dict(result,frontier=evidence)


if __name__=='__main__':
    with patch.object(transport.frozen,'Adapter',Observed):
        transport.main(sys.argv[1])
