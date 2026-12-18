"""Use the source-specific zero-flow correction also when measuring terminal wall candidates."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import phase4_hold_wall_worker as wall
from phase4_hold_self_flow_worker import zeroed

PROGRAM = sha256(Path(__file__).read_bytes()).hexdigest()


def measure(observer,reader,assets,frames,k,locator):
    anchor = None
    uses = 0

    def infer(channels,intrinsics,token):
        nonlocal anchor,uses
        pred,ms,ref = observer.infer(channels,intrinsics,token)
        if token is None:
            if anchor is not None:
                raise ValueError('duplicate source')
            anchor = pred
            return pred,ms,ref
        if anchor is None or uses:
            raise ValueError('missing or consumed source')
        current,cost,_ = observer.infer(channels,intrinsics,None)
        result = zeroed(pred,anchor,current)
        uses += 1
        return result,ms+cost,ref

    proxy = SimpleNamespace(infer=infer,decide_fn=observer.decide_fn)
    reply = wall.measure(proxy,reader,assets,frames,k,locator)
    if anchor is None or uses!=int(reply['current'] is not None):
        raise ValueError('unverified calibration')
    return dict(reply,flow_receipt=dict(program=PROGRAM,corrected_pairs=uses,
                                      wall_candidates=len(reply.get('wall_samples',[]))))


if __name__=='__main__':
    contour = wall.primary.contour
    locator = contour.Localizer(contour.load_profile(contour.MODEL.read_bytes(),contour.PIN))
    with patch.object(wall.primary.local,'measure',measure):
        wall.primary.local.serve(locator)
