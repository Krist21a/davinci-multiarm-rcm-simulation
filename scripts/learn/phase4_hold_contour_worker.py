"""Optical HOLD replay with an independently fitted inner-column contour detector."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import phase4_hold_local_worker as local
from phase4_hold_local_worker import native,predicates

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/vision'))
from phase4_hold_contour_fit import corrected,Localizer,load_profile

MODEL = ROOT/'validation/task/phase4_hold_visible_v2/profile.json'
PIN = 'e5239bb3785a7ce30acaaa9e48fdcdf07994f0867d122d02b3ae8ddf8a01c601'


def measure(observer,reader,assets,frames,k,locator):
    first,second = frames
    pred,_,token = observer.infer(np.ascontiguousarray(assets.image_channels(*first)),k,None)
    x,vis,mask,points = corrected(reader,pred,first[0],locator)
    ref = x,vis,reader.lift(mask,first[1],x,k,vis)
    reply = dict(measurement=observer.decide_fn(ref[2],ref[2]),
                 facts=native.facts(reader,mask,x,vis,ref[2]),current=None,points=points)
    if all(np.array_equal(a,b) for a,b in zip(first,second,strict=True)):
        return reply
    paired,_,_ = observer.infer(np.ascontiguousarray(assets.image_channels(*second)),k,token)
    pts,seen,mask,points = corrected(reader,paired,second[0],locator)
    fixed = SimpleNamespace(unpack=lambda data:(pts,seen,mask),track=reader.track,lift=reader.lift)
    log,xyz = predicates(fixed,ref,(*second,k),paired)
    moved,valid = reader.track(x,pts,paired['forward'][0].float().cpu().numpy(),
                              paired['backward'][0].float().cpu().numpy(),vis,seen)
    assert np.array_equal(reader.lift(mask,second[1],moved,k,valid),xyz,equal_nan=True)
    reply['current'] = dict(measurement=observer.decide_fn(ref[2],xyz),
                            facts=native.facts(reader,mask,moved,valid,xyz),points=points)
    reply['filter'] = log['surviving']
    return reply


if __name__=='__main__':
    locator = Localizer(load_profile(MODEL.read_bytes(),PIN))
    with patch.object(local,'measure',measure):
        local.serve(locator)
