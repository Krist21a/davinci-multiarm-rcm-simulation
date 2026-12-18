"""Select between two existing second-stroke segments before any closed adjustment."""
import numpy as np

import phase4_second_registration as candidate
from phase4_second_registration import path,check
from phase4_surface_channel import METAL_MM

MODES = ('original','length','mean','both')


def select(errors,mode):
    check(len(errors)==2 and np.isfinite(errors).all() and max(map(abs,errors))<=.400001
          and mode in MODES,'unsupported pair')
    if mode in MODES[:2]:
        return mode
    value = min(errors) if mode=='both' else sum(errors)/2.
    return 'length' if min(errors)>0. and value>METAL_MM else 'original'


def decision(frames,rows,station,model,mode):
    obs = path.pair(frames,rows,station,model,'near')
    check([r['steps'] for r in rows]==[264,265] and all(o['prefix']==3 for o in obs)
          and path.distance(*(o['target'] for o in obs))<=.40,'not the second closed approach')
    errors = [float(1000.*((o['tip']-model.pose(o['q'])[:,3])@o['v'])) for o in obs]
    return dict(mode=mode,method=select(errors,mode),errors_mm=errors,
                metal_mm=METAL_MM,ids=[o['digest'] for o in obs])


def propose(uncut,frames,rows,station,model,limits,protocol,settings,mode):
    receipt = decision(frames,rows,station,model,mode)
    item = candidate.propose(uncut,frames,rows,station,model,limits,protocol,settings,receipt['method'])
    check(item['sources'][1:]==receipt['ids'],'unbound segment')
    return dict(item,selection=receipt)
