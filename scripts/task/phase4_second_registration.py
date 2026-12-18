"""Register the observed second-stroke endpoint and closed start in a common camera frame."""
from unittest.mock import patch

import numpy as np

import phase4_chain_consensus as current
from phase4_chain_consensus import path,check

MODES = ('original','width','length','plane')
ORIGINAL = current.proposal
PROJECT = current.PROJECT


def displacement(mode,residual,u,v):
    """Restore only selected components of the observed metal minus encoder position."""
    check(mode in MODES[1:],'unknown registration')
    delta = path.geo.array(residual,(3,))
    axes = path.geo.orthogonal([u,v,np.cross(u,v)])
    check(np.linalg.norm(delta)<=.0004,'inconsistent camera registration')
    indices = {'width':(0,),'length':(1,),'plane':(0,1)}[mode]
    return sum((delta@axes[i])*axes[i] for i in indices)


def propose(uncut,frames,rows,station,model,limits,protocol,settings,mode):
    args = (uncut,frames,rows,station,model,limits,protocol,settings)
    if mode=='original':
        return ORIGINAL(*args)
    check(mode in MODES and [r['steps'] for r in rows]==[264,265]
          and [r['shutter']['serial'] for r in rows]==[13,14],'unbound second placement')
    views = path.pair(frames,rows,station,model,'near')
    check(all(o['prefix']==3 for o in views) and
          path.distance(*(o['target'] for o in views))<=.40,'changed second slit')
    tip = model.pose(views[-1]['q'])[:,3]
    residual = np.mean([o['tip']-tip for o in views],axis=0)

    def registered(o,*params):
        # The relative proposal subtracts the observed metal from the observed target.
        # Restoring both planar components therefore uses the absolute image target
        # in the slit plane, keeping the original relative depth and lever.
        delta = displacement(mode,residual,o['u'],o['v'])
        proposal = PROJECT(dict(o,front=o['front']+delta,target=o['target']+delta),*params)
        end = model.pose(np.asarray(proposal['hypothetical_q']))[:,3]
        check(all(path.distance(end,x['target'])<=.40 for x in views),'unsupported second aim')
        return dict(proposal,registration=dict(mode=mode,correction_mm=(1000.*delta).tolist(),
                    sources=[x['digest'] for x in views]))

    # Re-solve the bounded segment and both joint poses for each admissible basis.
    # The original raw views independently veto the path and blade orientation.
    with patch.object(current,'PROJECT',registered):
        return ORIGINAL(*args)
