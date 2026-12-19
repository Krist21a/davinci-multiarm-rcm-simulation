"""Non-actuating optical evaluation during fixed, bidirectional P1 fixture displacements."""
from unittest.mock import patch

import numpy as np

import phase4_split_view as prior
from phase4_split_view import (base,KEYS,STEP,TICKS,HOME,MODE,HD_KEYS,HD_TICKS,s,World,native,
                               script,install,seal,check,reader,optical,eye,fusion)
import phase4_side_crossover as stage
from phase4_support_ramp import targets,number

# Positive tokens move inward. Neither the cutter nor the observer can request any of these moves.
ORDERS = (
    (-1,-1,-1,-1,-1,0,1,1,1,0,1,1,1,1),
    (-2,-2,-2,-2,-2,0,2,2,2,0,2,2,2,2),
    (-1,-2,-1,-2,-1,-2,0,0,0,0,1,2,1,2),
    (1,-2,1,-2,1,-2,2,2,2,2,2,2,1,1),
)
LIMIT = .00025


def trajectory(order):
    check(tuple(order) in ORDERS and len(order)==14 and STEP==-.00005,'unregistered fixture')
    counts = [0,0]
    spent = [0,0]
    for token in order:
        check(type(token) is int and abs(token)<=2,'unknown step')
        i = abs(token)-1 if token else 0
        counts[i] += int(token>0)-int(token<0)
        spent[i] += int(bool(token))
        check(max(map(abs,counts))<=5 and max(spent)<=12,'excessive fixture travel')
        yield i,[v*STEP for v in counts]


def goals(initial,u,travel):
    check(len(travel)==2 and all(number(v) and abs(v)<=LIMIT for v in travel)
          and (list(travel)==[0.,0.] or any(t==list(travel) for o in ORDERS for _,t in trajectory(o))),
          'outside registered fixture')
    return np.stack([targets(initial,u,v)[j] for j,v in enumerate(travel)])


def feedback(initial,u,travel,actual):
    xyz = goals(initial,u,travel)
    m = np.asarray(actual,float)
    check(m.shape==(2,3,4) and np.isfinite(m).all(),'invalid pose')
    distance = np.linalg.norm(m[:,:,3]-xyz,axis=1)
    check((distance<=1.e-5).all() and (np.sum(m[:,:,1:3]*initial[:,:,1:3],axis=1)>.9999).all(),
          'changed support position or attitude')
    return dict(distance_mm=(1000.*distance).tolist(),
                displacement_mm=(1000.*((m[:,:,3]-initial[:,:,3])@u)*[-1.,1.]).tolist())


class Trial(prior.Trial):
    def challenge(self):
        # Only the isolated stimulus changes. Keep native IK, transaction and readback checks.
        with (patch.multiple(base,ORDERS=ORDERS,trajectory=trajectory),
              patch.multiple(stage,goals=goals,feedback=feedback)):
            base.Trial.challenge(self)


def worker(out,lua,port,jobs):
    with patch.object(native.prior,'Trial',Trial),patch.object(s,'World',World):
        return native.worker(out,lua,port,jobs)
