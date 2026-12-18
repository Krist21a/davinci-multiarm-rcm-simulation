"""Second-stage midpoint and current-exposure metal, direct wall and surface interlocks."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import phase4_second_channel as sensor
import phase4_second_dual as dual
import phase4_continuation_view as eyes
from phase4_second_dual import current,check,path

METHOD = 'midpoint'
METAL = 0.06093015270490456
FIT = dict(material=0.03464037751522793,metal=0.06882973507105423)
CLOSED,PREPARE = current.closed,current.prepare
control = current.control


def closed(*args):
    def solve(*inputs):
        return dual.propose(*inputs,METHOD,METAL)
    with patch.object(current,'proposal',solve):
        result = CLOSED(*args)
    choice = result['choice']
    reg = choice['registration']
    check(reg['mode']==METHOD and reg['sources']==result['digests']==choice['sources'][1:],
          'changed optical registration')
    return result


def measurement(frame,o,station):
    result = frame['result']
    m = result.get('second_surface')
    check(m and result['digest']==o['digest'] and m['edges']>=14 and m['rays']>=1200
          and m['blade_samples']>=220 and 0.<=m['scatter_mm']<.85,'missing current second surface')
    R,t = path.geo.orthogonal(station['cam_R']),path.geo.array(station['cam_t'],(3,))
    for key,point in (('tip_m',o['tip']),('raw_m',o['front'])):
        check(path.distance(R@path.geo.array(m[key],(3,))+t,point)<1.e-6,'wrong second exposure')
    mid = R@path.geo.array(m['neutral_m'],(3,))+t
    check(path.distance(mid,o['front'])<=.40 and
          abs(1000.*((mid-o['front'])@o['v'])-m['difference_mm'])<1.e-6,'changed second surface')
    return dict(m,digest=o['digest'])


def prepare(d,station,model,limits,protocol,settings):
    read = control.reading
    keys = control.NEAR+control.STAGED
    obs = [read(d,k,i,station,model) for i,k in enumerate(keys)]
    ref = current.adjustment.reference.reference(d['observations']['settled'],station)
    axes = control.consensus(obs)
    p = d['adjustment']['proposal']['choice']
    start,end = [model.pose(path.geo.array(p[k],(6,))) for k in ('start_q','hypothetical_q')]
    revised,proof = {},[]
    for k,o in zip(control.STAGED,obs[2:],strict=True):
        m = measurement(d['landmarks'][k],o,station)
        dual.verify(o,m,FIT,model,start,end,ref,axes)
        tip,face = dual.corrected(o,m,FIT,start[:,3])
        revised[k] = dict(o,tip=tip)
        proof.append(dict(digest=o['digest'],rays=m['rays'],fit_mm=FIT,
            raw_mm=float(1000.*((o['front']-o['tip'])@o['v'])),
            wall_mm=float(1000.*((o['front']-tip)@o['v'])),face_mm=float(1000.*((face-tip)@o['v']))))

    def checked(data,key,index,*args):
        check(data is d and key==keys[index],'unbound second reading')
        return revised[key] if key in revised else obs[index]

    # Reapply the unmodified interlocks and consume the very same two pre-move images.
    with patch.object(control,'reading',checked):
        base = PREPARE(d,station,model,limits,protocol,settings)
    return dict(base,second_surface=proof)


@contextmanager
def development():
    with patch.object(eyes,'channel',sensor.channel),patch.multiple(current,closed=closed,prepare=prepare):
        yield
