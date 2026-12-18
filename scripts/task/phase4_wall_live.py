"""Bind each wall measurement to its own closed exposure before the third opening."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import phase4_resume_surface as live
import phase4_wall_pose_support as method
import phase4_wall_channel as eye
import phase4_chain_visible as visible
from phase4_chain_direction import geo,tags,check

ORIGINAL = live.BASE


def measurement(frame,o,R):
    item = frame['result']
    m = item.get('direction_wall')
    check(m and item['digest']==o['digest'] and item['jaw']=='closed' and o['prefix']==5
          and m['rays']>=24 and m['edges']>=14 and 0.<=m['uncertainty_px']<.6,
          'missing current wall heading')
    for k,axis in (('original',o['v']),('u',o['u'])):
        check(np.allclose(R@geo.array(m[k],(3,)),axis,atol=1.e-8,rtol=0.),
              'different wall source axes')
    return dict(digest=o['digest'],axis=(R@geo.array(m['heading'],(3,))).tolist())


def prepare(d,n,station,model,limits):
    if n!=2:
        return ORIGINAL(d,n,station,model,limits)
    cycle = d['cycles']['2']
    R = geo.orthogonal(station['cam_R'])
    def corrected(views,ref):
        shots = [measurement(cycle['images'][k],o,R)
                 for k,o in zip(tags(2)[:4],views,strict=True)]
        return method.estimate(cycle['approach'],views,ref,shots)
    with patch.object(visible.local,'estimate',corrected):
        return visible.centre.prepare(d,2,station,model,limits,'registered')


@contextmanager
def development():
    with patch.object(live.sensor,'channel',eye.channel),patch.object(live,'BASE',prepare):
        yield
