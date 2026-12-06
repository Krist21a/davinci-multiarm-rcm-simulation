"""V3.4 isolated optical-only S2-C perception worker with robust staging."""
from types import FunctionType

import numpy as np

import s2c_online_perception_v2 as v2
import s2c_online_perception_v3_3 as v3_3

POSE_DLL = v3_3.POSE_DLL
POSE_DLL_SHA256 = v3_3.POSE_DLL_SHA256
BUNDLE_SHA256 = v3_3.BUNDLE_SHA256


def _unit(x):
    x=np.asarray(x,dtype=float)
    if x.shape!=(3,) or not np.isfinite(x).all():
        return None
    n=float(np.linalg.norm(x))
    if not np.isfinite(n) or n<=1e-12:
        return None
    return x/n


def _rotation(R):
    R=np.asarray(R,dtype=float)
    if R.shape!=(3,3) or not np.isfinite(R).all():
        return None
    if not np.allclose(R@R.T,np.eye(3),rtol=0,atol=1e-6) or abs(np.linalg.det(R)-1)>1e-6:
        return None
    return R


def staging_from_xyz(xyz,R,t):
    try:
        xyz=np.asarray(xyz,dtype=float)
        R=_rotation(R);t=np.asarray(t,dtype=float)
    except (TypeError,ValueError):
        return None
    if xyz.shape!=(4,4,3) or R is None or t.shape!=(3,) or not np.isfinite(t).all():
        return None
    def valid(p):
        return np.isfinite(p).all() and float(p[2])>0
    chords=[]
    for i in range(4):
        chosen=None
        for a,b in ((0,3),(0,2),(1,3),(1,2)):
            pa,pb=xyz[i,a],xyz[i,b]
            if valid(pa) and valid(pb):
                chord=pb-pa
                unit_chord=_unit(chord)
                if unit_chord is not None:
                    chosen=unit_chord
                    break
        if chosen is not None:
            chords.append(chosen)
    if len(chords)<3:
        return None
    op=_unit(np.median(np.asarray(chords),axis=0))
    if op is None or any(float(chord@op)<=0 for chord in chords):
        return None
    steps=[]
    for col in range(4):
        for r1 in range(4):
            for r2 in range(r1+1,4):
                pa,pb=xyz[r1,col],xyz[r2,col]
                if valid(pa) and valid(pb):
                    delta=(pb-pa)/float(r2-r1)
                    if np.isfinite(delta).all():
                        steps.append(delta)
    if len(steps)<6:
        return None
    med_step=np.median(np.asarray(steps),axis=0)
    if not np.isfinite(med_step).all():
        return None
    d=_unit(med_step-op*float(op@med_step))
    if d is None or abs(float(d@op))>1e-8:
        return None
    row0s=[]
    used=0
    for i in range(4):
        inner=xyz[i,1],xyz[i,2]
        outer=xyz[i,0],xyz[i,3]
        if all(valid(p) for p in inner):
            mid=(inner[0]+inner[1])/2
        elif all(valid(p) for p in outer):
            mid=(outer[0]+outer[1])/2
        else:
            continue
        used+=1
        row0s.append(mid-float(4+i)*med_step)
    if used<3:
        return None
    row0=np.median(np.asarray(row0s),axis=0)
    if not np.isfinite(row0).all():
        return None
    try:
        row0_world=R@row0+t
        direction_world=_unit(R@d)
        opening_raw=R@op
        if direction_world is None:
            return None
        opening_world=_unit(opening_raw-direction_world*float(direction_world@opening_raw))
        if opening_world is None:
            return None
        entrance_world=row0_world-.005*direction_world
    except (FloatingPointError,ValueError):
        return None
    for x in (row0_world,entrance_world,direction_world,opening_world):
        if x.shape!=(3,) or not np.isfinite(x).all():
            return None
    if abs(float(np.linalg.norm(direction_world))-1)>1e-8 or abs(float(np.linalg.norm(opening_world))-1)>1e-8 or abs(float(direction_world@opening_world))>1e-8:
        return None
    return dict(row0=[float(v) for v in row0_world],entrance=[float(v) for v in entrance_world],
                direction=[float(v) for v in direction_world],opening=[float(v) for v in opening_world])


def _observe_hold_with_staging():
    source=v2.OpticalWorker.observe_hold
    globs=dict(source.__globals__)
    globs['staging_from_xyz']=staging_from_xyz
    clone=FunctionType(source.__code__,globs,source.__name__,source.__defaults__)
    clone.__kwdefaults__=source.__kwdefaults__
    clone.__annotations__=dict(source.__annotations__)
    clone.__doc__=source.__doc__
    return clone


class OpticalWorker(v3_3.OpticalWorker):
    observe_hold=_observe_hold_with_staging()


install_boundary=v3_3.install_boundary


def main(argv):
    if len(argv)!=2:
        return 2
    import s2c_optical_assets_v1 as assets_mod
    assets_mod.load_deployment()
    if assets_mod.sha256(assets_mod.BUNDLE)!=BUNDLE_SHA256:
        raise RuntimeError('deployment bundle hash mismatch')
    install_boundary()
    worker = OpticalWorker()
    v2.serve(worker,argv[1])
    return 0


if __name__=='__main__':
    import sys
    raise SystemExit(main(sys.argv))
