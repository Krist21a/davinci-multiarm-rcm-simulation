"""Isolated left-side motion from a metal outline and an unmarked free corner.

A motion label says nothing about absolute width, right support or permission to move.
"""
import numpy as np
from phase4_transverse_observer import require,unit
from phase4_surface_transport import SEARCH

UNKNOWN = 'unresolved'
MODES = ('projected','depth')


def direction(value):
    if value is None or not np.isfinite(value):
        return UNKNOWN
    return 'inward' if value>.12 else 'outward' if value<-.12 else 'quiet'


def jointly(jaw,corner):
    a,b = direction(jaw),direction(corner)
    if a==UNKNOWN or a!=b or abs(jaw-corner)>.30:
        return UNKNOWN
    return a


def observe(first,last,track,k,u,ids):
    require(len(ids)==2 and ids[0]!=ids[1] and all(type(t) is str and len(t)==64 for t in ids))
    axis = unit(u)
    require(k.shape==(4,) and np.isfinite(k).all() and np.min(k[:2])>0.)
    values = {m:None for m in MODES}
    jaw = None
    if first and last:
        a,b = [np.asarray(c['uv'],float) for c in (first,last)]
        z,w = first['z'],last['z']
        require(a.shape==b.shape==(2,) and np.isfinite([a,b]).all() and .01<z<.30 and .01<w<.30)
        def project(uv):
            return float(-1000.*z*(uv/k[:2])@axis[:2])
        def ray(uv):
            return np.r_[(k[2:]-uv)/k[:2],1.]
        if max(abs(b-a))<SEARCH:
            values['projected'] = project(b-a)
            values['depth'] = float(1000.*(w*ray(b)-z*ray(a))@axis)
        if track and track['valid']:
            motion = np.asarray(track['forward']['uv'],float)
            require(motion.shape==(2,) and np.isfinite(motion).all() and max(abs(motion))<SEARCH
                    and 0.<=track['cycle_hd']<=1.5)
            jaw = project(motion)
    return dict(ids=ids,jaw=jaw,values=values,states={m:jointly(jaw,v) for m,v in values.items()})
