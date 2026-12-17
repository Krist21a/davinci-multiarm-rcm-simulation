"""Full READ verdicts for stepped simulations only. The host independently records 200 ms results."""
import math
import sys
from unittest.mock import patch

from phase4_distal_review_worker import Endpoint,transport


def functional(obj,reply,pending):
    """Only a completed optical certificate may differ from its wall-clock classification."""
    if reply.get('action')!='timeout':
        return reply
    if not (obj['state']==reply['state']=='READ' and obj['tick']==reply['tick']
            and obj['epoch']==reply['epoch'] and math.isfinite(reply['wall_ms']) and reply['wall_ms']>200.
            and reply.get('certificate')==reply['raw_action']
            and reply['raw_action'] in ('UNCUT','BELOW_CERT','TARGET_CERT')):
        return reply
    if obj['reference']:
        if not (reply['raw_action']=='UNCUT' and pending and pending['state']=='READ'
                and pending['tick']==obj['tick'] and pending['eligible'] is False
                and pending['value']['token'] is not None):
            return reply
        # The same pending token still needs the normal one-use acknowledgement after both lenses agree.
        pending['eligible'] = True
    return dict(reply,action=reply['raw_action'])


class Paused(Endpoint):
    def observe_read(self,obj,rgb,z,start):
        reply = super().observe_read(obj,rgb,z,start)
        return functional(obj,reply,self.pending)


if __name__=='__main__':
    with patch.object(transport.frozen,'Adapter',Paused):
        transport.main(sys.argv[1])
