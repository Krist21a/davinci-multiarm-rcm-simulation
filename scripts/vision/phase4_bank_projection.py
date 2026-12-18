"""Reproject a measured bank length into the frozen, supported optical station pair."""
from unittest.mock import patch

import numpy as np

import phase4_bank_frontier as aperture
import phase4_terminal_bank as bank
from phase4_plain_read import require

# Nonterminal optical calibration. The worker has no access to fit files, scenes or histories.
CAL = dict(gradient=0.003084226871344448,line=[1.0285629763743365,-0.3553419338035275],
           fit=[0.5451550220086065,0.],
           folds=[[0.5478627231218057,0.],[0.5484704733033829,0.],
                  [0.5407977482168932,0.],[0.5444627921051817,0.]])


def displacement(target,uv,depth,angle,mm):
    """Inverse perspective interpolation along the measured image normal. No change across banks."""
    require(uv.shape==(2,2) and depth.shape==(2,) and target.shape==(2,)
            and np.all((depth>.1)&(depth<.17)) and 8.<mm<10.)
    v = uv[1]-uv[0]
    n = np.array([np.sin(angle),-np.cos(angle)])
    require(v@v>=.25 and v@n<-.5 and 0.<=float((target-uv[0])@v/(v@v))<=1.)
    t = (mm-8.)*.5
    f = t*depth[1]/((1.-t)*depth[0]+t*depth[1])
    delta = (float(f)*(v@v)-(target-uv[0])@v)/(n@v)
    # Stay within one native sample of the face/wall interface, at most half into the face.
    require(-.5<=delta<=1.)
    return float(delta),delta*n


def verify(raw,reader,method,decoded,depth,k,front,describe,evidence):
    """Both projections must independently pass the unmodified head on the same decoded image."""
    require(raw['mm'] is not None and raw['optical'] is not None and raw['optical'].row10)
    point = np.asarray(front['rays']['fixed_face'])
    distance = bank.measure(front['banks'],CAL)
    evidence.update(measured=distance)
    original = reader.project
    samples = []
    def observe(target,ids,uv,centres,supported,scale,apex=None):
        loc = original(target,ids,uv,centres,supported,scale,apex)
        if apex is not None and loc is not None:
            require(list(ids[-2:])==[4,5] and list(reader.ROWS[-2:])==[8,10] and supported(4,5))
            samples.append((target.copy(),uv[-2:].copy(),centres[-2:,2].copy()))
        return loc
    with patch.object(reader,'project',observe):
        fixed = aperture.project(method,decoded,depth,k,point,work=False,prior=None)
    prior = describe(fixed)
    evidence.update(original=prior)
    require(prior['status']=='TARGET_CERT' and len(samples)==1)
    delta,offset = displacement(*samples[0],front['angle'],distance['mm'])
    evidence.update(delta_px=delta)
    result = aperture.project(method,decoded,depth,k,point+offset,work=False,prior=None)
    revised = describe(result)
    evidence.update(revised=revised)
    require(revised['status']=='TARGET_CERT' and abs(revised['mm']-distance['mm'])<=1.e-4)
    lo,hi = revised['interval']
    a,b = prior['interval']
    require(8.5<lo<=revised['mm']<=hi<10.5 and hi-lo<=.50 and max(lo,a)<=min(hi,b)
            and all(lo<=x<=hi for x in distance['banks_mm']+distance['fold_mm']))
    return result
