"""Passive, single-exposure evidence of an open slit beyond the third closure."""
import numpy as np

import phase4_aperture_state as aperture
from phase4_material_transport import K,require,validate

BANDS = ('near','middle','terminal','beyond')


def levels(pitch):
    require(.70<pitch<1.10)
    return (np.linspace(1.5,3.,7),np.linspace(4.,5.5,7),
            pitch*np.linspace(7.,8.5,7),pitch*np.linspace(9.,10.5,7))


def section(rgb,z,front,u,v,half,t):
    xyz = front+.001*(aperture.OFFSETS[:,None]*u+t*v)
    p = aperture.skin(xyz,rgb,K,np.cross(u,v),half)
    return None if p is None else aperture.direct.transect(rgb,z,*p)


def support(readings):
    require(len(readings)==7)
    hits = [x for x in readings if x is not None]
    unique = all(len({tuple(q['banks'][j]) for q in hits})==len(hits) for j in (0,1))
    enough = unique and len(hits)>=4
    width = float(np.median([q['width'] for q in hits])) if enough else None
    return dict(n=len(hits),distinct=unique,width=width,visible=enough)


def observe(frame,front,u,v,half,length):
    validate(frame)
    B = np.array([u,v])
    require(B.shape==(2,3) and np.shape(front)==(3,) and np.isfinite(front).all() and
            np.allclose(B@B.T,np.eye(2),atol=1.e-6,rtol=0.) and np.isfinite(length))
    pitch = float(length/13.)
    bands = {}
    for key,distances in zip(BANDS,levels(pitch),strict=True):
        rows = [section(*frame[:2],front,u,v,half,t) for t in distances]
        bands[key] = dict(summary=support(rows),rows=rows)
    visible = [bands[k]['summary']['visible'] for k in BANDS]
    return dict(pitch=pitch,bands=bands,extension=all(visible[:3]) and not visible[3],authority=False)
