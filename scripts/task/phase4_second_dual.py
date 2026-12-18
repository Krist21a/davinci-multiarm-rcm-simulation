"""Second-stroke registration and independent same-exposure closed placement checks."""
from unittest.mock import patch

import numpy as np

import phase4_second_registration as joint
from phase4_second_registration import current,path,check

MODES = ('original','length','midpoint','bounded')


def correction(error,metal,mode):
    """Stay between the absolute camera and tip-relative axial targets."""
    check(type(metal) is float and abs(metal)<=.15 and mode in MODES[2:]
          and np.isfinite(error) and abs(error)<=.400001,'unsupported metal offset')
    if mode=='midpoint':
        return .5*error
    return float(np.clip(metal,min(0.,error),max(0.,error)))


def propose(uncut,frames,rows,station,model,limits,protocol,settings,mode,metal):
    args = (uncut,frames,rows,station,model,limits,protocol,settings)
    if mode in MODES[:2]:
        return joint.propose(*args,mode)
    check([r['steps'] for r in rows]==[264,265] and
          [r['shutter']['serial'] for r in rows]==[13,14],'wrong placement')
    obs = path.pair(frames,rows,station,model,'near')
    check(all(o['prefix']==3 for o in obs) and
          path.distance(*(o['target'] for o in obs))<=.40,'inconsistent second views')
    origin = model.pose(obs[-1]['q'])[:,3]
    residual = np.mean([o['tip']-origin for o in obs],axis=0)
    def project(o,*params):
        v = o['v']
        error = float(1000.*(residual@v))
        delta = .001*correction(error,metal,mode)*v
        p = joint.PROJECT(dict(o,front=o['front']+delta,target=o['target']+delta),*params)
        end = model.pose(np.array(p['hypothetical_q']))[:,3]
        check(all(path.distance(end,x['target'])<=.40 for x in obs),'changed aim')
        return dict(p,registration=dict(mode=mode,error_mm=error,metal_mm=metal,
                    correction_mm=(1000.*delta).tolist(),sources=[x['digest'] for x in obs]))
    with patch.object(current,'PROJECT',project):
        return joint.ORIGINAL(*args)


def corrected(o,m,fit,origin):
    check('error' not in m and m['digest']==o['digest'] and m['rays']>=1200
          and all(type(fit[k]) is float and abs(fit[k])<=.15 for k in ('material','metal')),
          'unbound metal or face')
    delta = m['difference_mm']-fit['material']
    tip = o['tip']-.001*fit['metal']*o['v']
    check(abs(delta)<=.40 and path.distance(tip,origin)<=.40,'inconsistent surface or tip')
    return tip,o['front']+.001*delta*o['v']


def verify(o,m,fit,model,start,end,ref,axes):
    """Both raw and calibrated clearances remain vetoes. Neither measurement substitutes for another."""
    check((end[:,3]-start[:,3])@o['v']>0. and path.distance(end[:,3],o['target'])<=.40,
          'terminal point mismatch')
    raw = start.copy()
    raw[:,3] = o['tip']
    check(path.clearance(model,raw,o['front'],o['v'])>=.40,'raw blade clearance')
    seen = start.copy()
    seen[:,3],face = corrected(o,m,fit,start[:,3])
    for front in (o['front'],face):
        for pose in (start,seen):
            check(path.clearance(model,pose,front,o['v'])>=.40 and all(
                current.adjustment.orientation(dict(axes=b),front,model,pose,end)['ok']
                for b in (ref['axes'],axes)),'unsupported closed position')
