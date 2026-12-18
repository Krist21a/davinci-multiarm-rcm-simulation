"""Diagnostic measurement on fixed inner contour rays. No state, actuation or access to truth."""
import numpy as np

import phase4_transverse_observer as transverse
from phase4_transverse_observer import local,require


def direct(frame,points,hd,k):
    """Use only current visible surface depth. A missing contour or depth remains missing."""
    require(len(points)==4 and all(np.shape(v)==(4,) and np.isfinite(v).all() and
            (v[:2]>0).all() for v in (k,hd)))
    xyz = np.zeros((4,3))
    for i,p in enumerate(points):
        if p is None:
            continue
        uv = np.asarray(p,float)
        require(uv.shape==(2,) and np.isfinite(uv).all())
        native = k[2:]+(uv-hd[2:])*k[:2]/hd[:2]
        q = local.lift(frame,native,k)
        if q is not None:
            xyz[i] = q
    return xyz


def compare(pair,points,obs,axes,hd,k):
    """No change to the corner transport, outer samples, jaw, direction or dispersion tests."""
    before,after = (np.asarray(obs[name],float).copy() for name in ('reference','current'))
    require(len(pair)==len(points)==len(axes)==2 and before.shape==after.shape==(4,4,3)
            and np.isfinite([before,after]).all())
    counts = []
    for a,image,landmarks in zip((before,after),pair,points,strict=True):
        a[:,2] = direct(image,landmarks,hd,k)
        counts.append(int((a[:,2,2]>0.).sum()))
    m,n = (transverse.span(before,after,u) for u in axes)
    jaw,corner = obs.get('jaw_mm'),obs.get('corner_mm')
    valid = bool(obs['jaw'] and obs['jaw']['valid'] and jaw is not None and corner is not None)
    def accepts(a,b):
        return bool(valid and transverse.agrees(m,n,a,b) and m['action']=='would_pull')
    ok = accepts(jaw,corner)
    conflicts = [accepts(-jaw,corner),accepts(jaw,-corner),accepts(-jaw,-corner)] if valid else []
    return dict(counts=counts,width=m,chord=n,pull=ok,conflicts=conflicts)
