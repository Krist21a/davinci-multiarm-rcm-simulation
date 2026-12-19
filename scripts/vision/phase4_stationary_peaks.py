"""Bidirectional wide-view motion check. A veto only, never proof of material support."""
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_global_change as change
from phase4_global_change import shaft,require

FEATURES = ('texture','outline')


def motion(pair,axis,side):
    """Test the integer peak and whether the two orders resolve the same direction.

    With a negative second measurement the reverse correspondence has been put into
    the forward coordinate system. Their span is a diagnostic, not a confidence level.
    """
    require(side in shaft.SIDES and np.shape(axis)==(3,) and np.isfinite(axis).all()
            and abs(np.linalg.norm(axis)-1.)<1.e-6)
    evidence = {}
    for k in FEATURES:
        value = pair[k]
        if value['mm'] is None:
            return dict(observed=False,center=False,unresolved=False,channels={})
        f,b = value['forward'],value['reverse']
        uv = np.array([f['uv'],b['uv']],float)
        require(uv.shape==(2,2) and np.isfinite(uv).all() and np.isfinite(value['mm']) and
                all(q['score']>=.8 and q['coverage']>=.75 for q in (f,b)) and
                value['cycle_px']<=.75 and abs(value['cycle_px']-np.linalg.norm(uv.sum(axis=0)))<1.e-9)
        # Interpolation from an interior maximum can move by at most half a pixel.
        # A tie has no unique stationary integer maximum.
        projected = uv@np.asarray(axis[:2]) * [1.,-1.]
        lo,hi = sorted(map(float,projected))
        evidence[k] = dict(center=bool((abs(uv)<.5).all()),span_px=[lo,hi],
                           direction=1 if lo>0. else -1 if hi<0. else 0,mm=value['mm'],
                           peak=float(np.max(abs(uv))),cycle_px=value['cycle_px'])
    common = {e['direction'] for e in evidence.values()}
    return dict(observed=True,center=all(e['center'] for e in evidence.values()),
                unresolved=0 in common,channels=evidence)


def screen(pairs,axis):
    require(list(pairs)==list(shaft.SIDES))
    sides = {s:motion(p,axis,s) for s,p in pairs.items()}
    center = all(x['center'] for x in sides.values())
    # Any resolved displacement in both channels on one side prevents a stationary recheck.
    # Do not count the right texture in jaw_texture a second time.
    return dict(sides=sides,center=center,bracket=center and all(x['unresolved'] for x in sides.values()),
                authority=False)


def observe(anchor,now,axis):
    ids = [change.fingerprint(x) for x in (anchor,now)]
    require(ids[0]!=ids[1])
    start = perf_counter_ns()
    parts = [shaft.components(x) for x in (anchor,now)]
    with patch.object(shaft,'RADIUS',change.RADIUS):
        pairs = shaft.compare(*parts,axis)
    report = screen(pairs,axis)
    elapsed = (perf_counter_ns()-start)*1.e-6
    for side in shaft.SIDES:
        for k in FEATURES:
            incomplete = dict(pairs)
            incomplete[side] = dict(pairs[side],**{k:dict(mm=None)})
            result = screen(incomplete,axis)
            require(not result['center'] and not result['bracket'])
    return dict(report,images=ids,pairs=pairs,axis=axis.tolist(),ms=elapsed,negative_controls=4)
