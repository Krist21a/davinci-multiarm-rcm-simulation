"""Sample column 14 depth at the observed contour only after all paired flow vetoes."""
import sys
from unittest.mock import patch

import numpy as np

import phase4_hold_contour_worker as contour
from phase4_hold_contour_worker import local,native,predicates,corrected,SimpleNamespace


def measured(moved,target,valid):
    result = moved.copy()
    result[valid[:,2],2] = target[valid[:,2],2]
    return result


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
    observed = measured(moved,pts,valid)
    actual = reader.lift(mask,second[1],observed,k,valid)
    assert np.array_equal(actual[:,[0,1,3]],xyz[:,[0,1,3]],equal_nan=True)
    reply['current'] = dict(measurement=observer.decide_fn(ref[2],actual),
                            facts=native.facts(reader,mask,observed,valid,actual),points=points)
    reply['filter'] = dict(log['surviving'],depth=np.isfinite(actual).all(2).sum(0).tolist())
    reply['flow_depth'] = log['surviving']['depth']
    return reply


if __name__=='__main__':
    locator = contour.Localizer(contour.load_profile(contour.MODEL.read_bytes(),contour.PIN))
    with patch.object(local,'measure',measure):
        local.serve(locator)
