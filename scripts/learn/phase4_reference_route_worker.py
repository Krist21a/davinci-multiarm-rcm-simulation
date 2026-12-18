"""Use projected interpolation only in the integrated paused reader's intact branch."""
import sys
from unittest.mock import patch

import phase4_reference_adapter_worker as axis
from phase4_paused_review_worker import Paused,transport


class Combined(Paused,axis.Adapter):
    """Keep the original post-cut and distal workers and the original stepped clock."""
    def decide(self,obj,rgb,z):
        if not obj.get('reference'):
            return super().decide(obj,rgb,z)
        counts = dict(mode=axis.MODE,calls=0,rays=0,changed=0)
        reference,sample = axis.reference,axis.sample

        def traced(*args,**kw):
            counts['calls'] += 1
            return reference(*args,**kw)

        def measure(xy,raw,depth,label,color,mode):
            value = sample(xy,raw,depth,label,color,mode)
            counts['rays'] += 1
            counts['changed'] += int(abs(value-float(depth[1,1]))>1.e-10)
            return value

        with patch.object(axis,'reference',traced),patch.object(axis,'sample',measure):
            reply = super().decide(obj,rgb,z)
        if reply.get('raw_action')=='UNCUT' and counts['calls']!=1:
            raise ValueError('unmeasured reference')
        return dict(reply,sampling=counts)


if __name__=='__main__':
    with patch.object(transport.frozen,'Adapter',Combined):
        transport.main(sys.argv[1])
