"""Use native surface colour and measured depth for every inner station, with no fallback."""
from unittest.mock import patch

import numpy as np

from phase4_hold_measured_worker import contour,local,predicates,corrected,SimpleNamespace,measured
from phase4_plain_read import face


def lift(reader,mask,image,xy,k,valid):
    """Two disjoint optical masks. Keep the other three columns on the frozen HD segmenter."""
    rgb,z = image
    tissue = face(rgb)&np.isfinite(z)&(z>0)
    inner = np.zeros_like(valid)
    inner[:,2] = valid[:,2]
    outer = valid&~inner
    xyz = reader.lift(mask,z,xy,k,outer)
    xyz[:,2] = reader.lift(tissue,z,xy,k,inner)[:,2]
    # In addition to the original robust plane, require agreement at the measured centre.
    on = np.zeros_like(valid)
    for i,j in np.argwhere(valid):
        q = xy[i,j]
        if not (np.isfinite(q).all() and (q>=0.).all() and (q<=np.asarray(z.shape[::-1])-1).all()):
            continue
        u,v = np.rint(q).astype(int)
        on[i,j] = tissue[v,u] if j==2 else mask[v,u]==1
        if j==2 and (not on[i,j] or abs(xyz[i,j,2]-z[v,u])>.003):
            xyz[i,j] = np.nan
    finite = np.isfinite(xyz).all(2)
    assert not np.any(finite&~on)
    pairs = {}
    for cols,(lo,hi) in zip(reader.PAIRS,((14.,28.),(8.,18.),(8.,18.)),strict=True):
        a,b = map(reader.COLS.index,cols)
        width = np.linalg.norm(xyz[:,a]-xyz[:,b],axis=1)*1000.
        pairs['-'.join(map(str,cols))] = int(np.count_nonzero((lo<=width)&(width<=hi)))
    facts = dict(visible=int(valid.sum()),on_sheet=int(on.sum()),lifted=int(finite.sum()),pairs=pairs,
                 sheet_pixels=int((mask==1).sum()),surface_pixels=int(tissue.sum()),
                 by_column=finite.sum(0).tolist(),xyz=np.where(finite[...,None],xyz,0.).tolist())
    return xyz,facts


def measure(observer,reader,assets,frames,k,locator):
    first,second = frames
    pred,_,token = observer.infer(np.ascontiguousarray(assets.image_channels(*first)),k,None)
    x,vis,mask,points = corrected(reader,pred,first[0],locator)
    initial,facts = lift(reader,mask,first,x,k,vis)
    ref = x,vis,initial
    reply = dict(measurement=observer.decide_fn(initial,initial),facts=facts,current=None,points=points)
    if all(np.array_equal(a,b) for a,b in zip(first,second,strict=True)):
        return reply
    paired,_,_ = observer.infer(np.ascontiguousarray(assets.image_channels(*second)),k,token)
    pts,seen,mask,points = corrected(reader,paired,second[0],locator)
    fixed = SimpleNamespace(unpack=lambda data:(pts,seen,mask),track=reader.track,lift=reader.lift)
    log,xyz = predicates(fixed,ref,(*second,k),paired)
    moved,valid = reader.track(x,pts,paired['forward'][0].float().cpu().numpy(),
                              paired['backward'][0].float().cpu().numpy(),vis,seen)
    observed = measured(moved,pts,valid)
    actual,facts = lift(reader,mask,second,observed,k,valid)
    assert np.array_equal(actual[:,[0,1,3]],xyz[:,[0,1,3]],equal_nan=True)
    reply['current'] = dict(measurement=observer.decide_fn(initial,actual),facts=facts,points=points)
    reply['filter'] = dict(log['surviving'],depth=facts['by_column'])
    reply['flow_depth'] = log['surviving']['depth']
    return reply


if __name__=='__main__':
    locator = contour.Localizer(contour.load_profile(contour.MODEL.read_bytes(),contour.PIN))
    with patch.object(local,'measure',measure):
        local.serve(locator)
