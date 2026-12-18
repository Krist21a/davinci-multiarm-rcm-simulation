"""Optical-only comparison of native and independently zeroed forward/backward fields."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import phase4_hold_face_worker as original


def zeroed(pair,first,second):
    """Each field is expressed on its own source grid. Do not synthesize the reverse field."""
    fields = {}
    for key,source in (('forward',first),('backward',second)):
        value,bias = pair[key],source[key]
        if value.shape!=bias.shape:
            raise ValueError('different flow grids')
        fields[key] = value.float()-bias.float()
    return dict(pair,**fields)


def trace(reader,ref,cur,pred):
    from scipy import ndimage
    x,visible = ref
    y,seen = cur
    forward,backward = (pred[key][0].float().cpu().numpy() for key in ('forward','backward'))
    moved,ok = reader.track(x,y,forward,backward,visible,seen)
    uv = ((moved+.5)/4-.5).reshape(-1,2)
    reverse = np.stack([ndimage.map_coordinates(v,uv[:,::-1].T,order=1,mode='constant',cval=np.nan)
                        for v in backward],1).reshape(4,4,2)
    cycle = np.linalg.norm(moved+reverse-x,axis=2)
    distance = np.linalg.norm(moved-y,axis=2)
    common = visible&seen
    if not np.array_equal(ok,common&(cycle<=1.5)&(distance<=4.)):
        raise ValueError('unreproduced optical gate')
    def columns(array):
        return [[float(v) if np.isfinite(v) else None for v in row] for row in array[:,[0,2]]]
    return dict(common=common[:,[0,2]].tolist(),accepted=ok[:,[0,2]].tolist(),
                cycle=columns(cycle),distance=columns(distance),dx=columns((moved-x)[:,:,0]),
                dy=columns((moved-x)[:,:,1]))


def measure(observer,reader,assets,frames,k,locator):
    cached = []

    def capture(*args):
        result = observer.infer(*args)
        cached.append(result)
        return result

    def run(infer):
        proxy = SimpleNamespace(infer=infer,decide_fn=observer.decide_fn)
        return original.measure(proxy,reader,assets,frames,k,locator)

    native = run(capture)
    if native['current'] is None:
        return dict(native=native,calibrated=native,trace=None)
    first,_,token = cached[0]
    pair = cached[1][0]
    second = observer.infer(np.ascontiguousarray(assets.image_channels(*frames[1])),k,None)[0]
    adjusted = zeroed(pair,first,second)
    reused = iter([cached[0],(adjusted,0.,token)])
    calibrated = run(lambda *_:next(reused))
    ref,cur = [original.corrected(reader,p,rgb,locator)[:2]
               for p,(rgb,_) in zip((first,pair),frames,strict=True)]
    diagnostics = {name:trace(reader,ref,cur,p) for name,p in (('native',pair),('calibrated',adjusted))}
    return dict(native=native,calibrated=calibrated,trace=diagnostics)


if __name__=='__main__':
    contour = original.contour
    locator = contour.Localizer(contour.load_profile(contour.MODEL.read_bytes(),contour.PIN))
    with patch.object(original.local,'measure',measure):
        original.local.serve(locator)
