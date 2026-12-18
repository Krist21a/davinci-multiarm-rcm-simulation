"""Use the existing HD face reader with source-specific optical zero-motion subtraction."""
from types import SimpleNamespace
from unittest.mock import patch

from phase4_hold_self_flow_worker import original,zeroed


def measure(observer,reader,assets,frames,k,locator):
    anchor = None

    def infer(channels,intrinsics,token):
        nonlocal anchor
        pred,ms,ref = observer.infer(channels,intrinsics,token)
        if token is None:
            anchor = pred
            return pred,ms,ref
        if anchor is None:
            raise ValueError('missing optical reference')
        current,cost,_ = observer.infer(channels,intrinsics,None)
        return zeroed(pred,anchor,current),ms+cost,ref

    proxy = SimpleNamespace(infer=infer,decide_fn=observer.decide_fn)
    return original.measure(proxy,reader,assets,frames,k,locator)


if __name__=='__main__':
    contour = original.contour
    locator = contour.Localizer(contour.load_profile(contour.MODEL.read_bytes(),contour.PIN))
    with patch.object(original.local,'measure',measure):
        original.local.serve(locator)
