"""Keep the integrated reference reader. Reproject only a supported terminal aperture."""
import sys
from unittest.mock import patch

from phase4_reference_route_worker import Combined,transport
from phase4_paused_review_worker import functional
from phase4_distal_review_worker import Inward,grid,lattice,distal,SETTING,bank
import phase4_bank_projection as projection


class Calibrated(Combined):
    def observe_read(self,obj,rgb,z,start):
        if obj['reference'] or obj['K'][3]!=.30 or obj['epoch']!=4:
            return super().observe_read(obj,rgb,z,start)
        if obj['tick']!=37:
            raise ValueError('unexpected distal read')
        native = rgb[transport.window.REGION],z[transport.window.REGION]
        arrays = grid.NATIVE(*native,SETTING[:2])
        for a in arrays:
            a.flags.writeable = False
        request = dict(obj,K=[*obj['K'][:3],SETTING[1]])
        reader = self.optics.slit_reader
        original = reader.read_geometry
        evidence = {}

        def describe(record):
            obs = self.optics.scale.observation(record,None)
            cert = self.optics.scale.issue(obs,self.deployment['head'],self.deployment['q_single'])
            return dict(mm=obs['mm'],**cert)

        def measure(decoded,depth,k,*,work,prior):
            if work or prior is not None or evidence:
                raise ValueError('unbound terminal projection')
            raw = original(decoded,depth,k,work=False,prior=None)
            evidence.update(setting=list(SETTING),network_mm=raw['mm'],reason=raw['reason'])
            try:
                front = bank.locate(*native)
                evidence['front'] = front
                result = projection.verify(raw,reader,original,decoded,depth,k,front,describe,evidence)
            except bank.Unreadable:
                evidence['accepted'] = False
                # No target is issued on an invalid projection. No second read or retry.
                return dict(raw,mm=None,optical=None,reason='unconfirmed_terminal_aperture')
            evidence['accepted'] = True
            return result

        images = tuple(transport.window.Rays(a) for a in arrays)
        with patch.object(reader,'read_geometry',measure),patch.object(lattice,'aligned',distal):
            result = Inward.observe_read(self,request,*images,start)
        return dict(functional(obj,result,self.pending),distal=evidence)


if __name__=='__main__':
    with patch.object(transport.frozen,'Adapter',Calibrated):
        transport.main(sys.argv[1])
