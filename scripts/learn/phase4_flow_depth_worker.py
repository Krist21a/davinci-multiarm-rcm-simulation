"""Freeze detector, RGB, station depth and all gates. Change only the depth fed to optical flow."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import ndimage

from phase4_hold_self_flow_worker import original,zeroed,trace


def continuous(z):
    """Median at observed centres only, on complete local surfaces with no depth discontinuity."""
    good = np.isfinite(z)&(z>0.)
    valid = ndimage.binary_erosion(good,structure=np.ones((3,3),bool))
    near = ndimage.minimum_filter(z,3)
    far = ndimage.maximum_filter(z,3)
    return np.where(valid&((far-near)<=.003),ndimage.median_filter(z,3),z)


def measure(observer,reader,assets,frames,k,locator):
    def infer(frame):
        return np.ascontiguousarray(assets.image_channels(*frame))

    def run(first,other):
        feed = iter([first,(other,0.,first[2])])
        proxy = SimpleNamespace(infer=lambda *_:next(feed),decide_fn=observer.decide_fn)
        return original.measure(proxy,reader,assets,frames,k,locator)

    a,b = frames
    first = observer.infer(infer(a),k,None)
    if all(np.array_equal(x,y) for x,y in zip(a,b,strict=True)):
        baseline = run(first,None)
        return dict(native=baseline,calibrated=baseline,filtered=baseline,trace=None)
    pair = observer.infer(infer(b),k,first[2])[0]
    last = observer.infer(infer(b),k,None)[0]
    raw = zeroed(pair,first[0],last)
    ra,rb = [(rgb,continuous(z)) for rgb,z in frames]
    a0,_,token = observer.infer(infer(ra),k,None)
    b0 = observer.infer(infer(rb),k,None)[0]
    pair0 = observer.infer(infer(rb),k,token)[0]
    delta = zeroed(pair0,a0,b0)
    smooth = dict(pair,forward=delta['forward'],backward=delta['backward'])
    ref,cur = [original.corrected(reader,p,rgb,locator)[:2]
               for p,(rgb,_) in zip((first[0],pair),frames,strict=True)]
    diagnostics = {name:trace(reader,ref,cur,p) for name,p in (
        ('native',pair),('calibrated',raw),('filtered',smooth))}
    return dict(native=run(first,pair),calibrated=run(first,raw),filtered=run(first,smooth),trace=diagnostics)


if __name__=='__main__':
    contour = original.contour
    locator = contour.Localizer(contour.load_profile(contour.MODEL.read_bytes(),contour.PIN))
    with patch.object(original.local,'measure',measure):
        original.local.serve(locator)
