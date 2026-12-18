"""Route an incomplete native visibility map before any geometric decisions. No changes to WORK."""
import sys
from unittest.mock import patch

import numpy as np
from scipy import ndimage

import phase4_reference_scales as scales
from phase4_bank_route_worker import Calibrated,transport

SCALE = 1.125


def choose(seen,labels,paired):
    """Keep entire native read on visible entries, a missing bank or any contiguous gap."""
    if (seen.shape!=(15,) or labels.shape!=(128,128) or paired.shape!=(6,)
            or seen.dtype.kind!='b' or paired.dtype.kind!='b' or not np.isin(labels,range(6)).all()):
        raise ValueError('invalid entry segmentation')
    cc,_ = ndimage.label(labels==1)
    gap = bool(np.any(np.bincount(cc.ravel())[1:]>=2))
    complete = bool(seen[3:9].all())
    banks = bool(paired[:3].all())
    return dict(visible=complete,banks=banks,gap=gap,scale=SCALE if not complete and banks and not gap else 1.)


class Visibility(Calibrated):
    def _slit_forward_only(self,rc,zc,k,obj,state):
        if state!='READ' or not obj['reference'] or obj['K'][3]!=.30:
            return super()._slit_forward_only(rc,zc,k,obj,state)
        if (obj['epoch'],obj['tick'])!=(0,4) or self.route_info is not None:
            raise ValueError('unexpected reference')
        model = sys.modules[type(self.slit).__module__]
        reader = self.optics.slit_reader
        original = self.slit.forward

        def optical(ref,cur,K):
            native = original(ref,cur,K)
            xy,seen,_,_,_,labels,_,_ = next(reader.decode(native))
            paired = reader.geometry.optical.paired_banks(labels,xy[3:].reshape(6,2,2),
                                                         max(1,round(k[0]/457.2)))
            self.route_info = choose(seen,labels,paired)
            return scales.estimate(model,original,ref,cur,K,native,self.route_info['scale'])

        with patch.object(self.slit,'forward',optical):
            x,p,ms,token = super()._slit_forward_only(rc,zc,k,obj,state)
        # The persistent token must be the exact original four-channel tensor.
        actual = token[0].detach().cpu().numpy()
        if not np.array_equal(actual,reader.image_channels(rc,zc)):
            raise ValueError('changed native reference')
        return x,p,ms,token

    def decide(self,obj,rgb,z):
        self.route_info = None
        reply = super().decide(obj,rgb,z)
        if obj.get('reference'):
            if self.route_info is None or reply.get('raw_action') in ('inference_error','missing','stale'):
                raise ValueError('unmeasured reference')
            return dict(reply,visibility_route=self.route_info)
        if self.route_info is not None:
            raise ValueError('unexpected zoom outside initial read')
        return reply


if __name__=='__main__':
    with patch.object(transport.frozen,'Adapter',Visibility):
        transport.main(sys.argv[1])
