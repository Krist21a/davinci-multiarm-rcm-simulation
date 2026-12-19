"""Track both visible material stations with native contour evidence. No tool motion input."""
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

if __name__=='__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('vision','learn')]

from phase4_narrow_observer import fingerprint
from phase4_plain_read import require
import phase4_surface_transport as local
from phase4_hold_contour_fit import MINIMUM,MARGIN
from phase4_pitch_hold_worker import K as HD_K

# Calibrated central WORK crop. Do not accept resized frames.
SHAPE = (1088,1152)
F = 960./np.tan(np.deg2rad(18.))
K = np.array([F,F,575.5,543.5])
SCALE = F/HD_K[0]
PAIRS = ((0,1),(0,2),(0,3),(0,4),(1,2),(1,3),(3,4))


def supported(hit):
    """Peak quality is a diagnostic. A strong peak need not follow the same material."""
    return bool(hit and hit['valid'] and all(hit[d]['score']>=MINIMUM and
                hit[d]['gap']>=MARGIN for d in ('forward','backward')))


def inspect(frame,point):
    """Texture, tool intrusion and tissue availability in the native depth-fit window."""
    rgb,depth = frame
    x,y = np.rint(point).astype(int)
    r = round(6*K[0]/457.2)
    if min(x,y,depth.shape[0]-1-y,depth.shape[1]-1-x)<r:
        return None
    region = np.s_[y-r:y+r+1,x-r:x+r+1]
    patch = rgb[region]
    mask = local.face(patch)
    values = patch[mask]
    return dict(face=int(mask.sum()),metal=int(local.metal(patch).sum()),
                wall=int(local.wall(patch).sum()),centre=bool(mask[r,r] and depth[y,x]>0.),
                uniform=bool(len(values) and (values==values[0]).all()))


def pair(a,b,xyz):
    require(xyz.shape==(4,2,3) and np.isfinite(xyz).all() and (xyz[:,:,2]>0.).all())
    uv = local.rays(xyz.reshape(-1,3),K).reshape(4,2,2)
    require(((uv>=0.)&(uv<np.array(SHAPE[::-1]))).all())
    initial,moved = np.zeros_like(xyz),np.zeros_like(xyz)
    confidence = np.zeros((4,2),bool)
    evidence = []
    for i,j in np.ndindex((4,2)):
        p = uv[i,j]
        hit = local.track(a,b,p,'stock',SCALE)
        q = p+hit['forward']['uv'] if hit and hit['valid'] else None
        first = local.lift(a,p,K)
        last = local.lift(b,q,K) if q is not None else None
        accepted = first is not None and last is not None
        if accepted:
            initial[i,j],moved[i,j] = first,last
            confidence[i,j] = supported(hit)
        evidence.append(dict(row=i+4,column=(1,14)[j],hit=hit,accepted=accepted,
                 strong=bool(confidence[i,j]),source=inspect(a,p),
                 target=inspect(b,q) if q is not None else None))
    return dict(start=initial.tolist(),end=moved.tolist(),evidence=evidence)


def evaluate(raw):
    names = ('rgb','depth','valid','anchor')
    require(raw.files==[f'{key}_{i}' for i in range(5) for key in names])
    images,anchors,ids = [],[],[]
    for i in range(5):
        rgb,z,valid,xyz = (raw[f'{key}_{i}'] for key in names)
        require(rgb.dtype==np.uint8 and rgb.shape==(*SHAPE,3) and z.dtype==np.float32 and
                valid.dtype==bool and z.shape==valid.shape==SHAPE and np.isfinite(z).all()
                and (z>=0.).all() and np.array_equal(valid,z>0.) and xyz.dtype==np.float64
                and xyz.shape==(4,2,3) and np.isfinite(xyz).all() and (xyz[:,:,2]>0.).all())
        images.append((rgb,z))
        ids.append(fingerprint((rgb,z,valid)))
        anchors.append(xyz)
    require(len(set(ids))==len(ids))
    measurements = []
    for i,j in PAIRS:
        # Only the earlier image's landmarks are supplied to the matcher.
        obs = pair(images[i],images[j],anchors[i])
        for missing in (i,j):
            rgb,z = images[missing]
            bad = (rgb,np.zeros_like(z))
            test = pair(bad if i==missing else images[i],bad if j==missing else images[j],anchors[i])
            require(not any(item['accepted'] for item in test['evidence']))
        measurements.append(dict(obs,indices=[i,j],missing_depth=2))
    return dict(images=ids,anchors=[p.tolist() for p in anchors],measurements=measurements)


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        print(json.dumps(evaluate(raw),allow_nan=False))
