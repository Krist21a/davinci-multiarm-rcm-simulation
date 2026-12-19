"""Image-only silhouette projection on the unprinted sheet, excluding visible metal."""
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage

if __name__=='__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('vision','learn')]

from phase4_narrow_observer import fingerprint
from phase4_plain_read import face,wall,require
from phase4_open_visible_entry import metal

UNKNOWN = 'unresolved'


def stage(fraction):
    if fraction is not None and np.isfinite(fraction):
        for centre,state in ((0.,'displaced'),(.5,'partial'),(1.,'returned')):
            if abs(fraction-centre)<.25:
                return state
    return UNKNOWN


def features(frame):
    rgb,z,valid = frame
    require(rgb.dtype==np.uint8 and z.dtype==np.float32 and z.ndim==2 and rgb.shape==(*z.shape,3)
            and valid.shape==z.shape and valid.dtype==bool and np.array_equal(valid,z>0.)
            and np.isfinite(z).all() and (z>=0.).all())
    sheet = face(rgb)|wall(rgb)
    # Mask the union of instruments across the whole comparison. Reject missing sheet depth.
    omit = ndimage.binary_dilation(metal(rgb),iterations=3)|(sheet&~valid)
    return sheet,omit


def project(features):
    """A binary chord projection. One vote for every differing, non-occluded anchor pixel."""
    require(len(features)==4)
    still,home,peak,now = [v[0] for v in features]
    visible = ~np.logical_or.reduce([v[1] for v in features])
    changed = visible&(home!=peak)
    count = int(changed.sum())
    noise = int((visible&(home!=still)).sum())
    votes = int((changed&(home==now)).sum())
    other = int((visible&(home==peak)&(now!=home)).sum())
    ratio = votes/count if count>4*noise and all((v&visible).any() for v in (still,home,peak,now)) else None
    return dict(pixels=count,noise=noise,home_votes=votes,other=other,fraction=ratio,state=stage(ratio))


def evaluate(raw):
    count = len(raw.files)//3
    require(count in (5,6) and raw.files==[f'{name}_{i}' for i in range(count)
                                          for name in ('rgb','depth','valid')])
    images,seg = [],[]
    for i in range(count):
        frame = tuple(raw[f'{key}_{i}'] for key in ('rgb','depth','valid'))
        sig = fingerprint(frame)
        require(sig not in images and (not seg or seg[0][0].shape==frame[1].shape))
        images.append(sig)
        seg.append(features(frame))
    result = []
    for i in range(3,count):
        seq = [*seg[:3],seg[i]]
        label = project(seq)
        for j in range(4):
            bad = list(seq)
            mask,omit = seq[j]
            bad[j] = (mask,omit|mask)
            require(project(bad)['state']==UNKNOWN)
        require(project([seg[0],seg[1],seg[0],seg[i]])['state']==UNKNOWN)
        result.append(dict(label,missing=4,stationary=1))
    return dict(images=images,observations=result)


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        print(json.dumps(evaluate(raw),allow_nan=False))
