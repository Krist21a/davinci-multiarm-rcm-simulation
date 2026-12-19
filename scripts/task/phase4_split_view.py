"""Prospective paired motion sensing. The predeclared fixture is the only source of motion."""
from unittest.mock import patch

import phase4_bank_challenge as base
from phase4_bank_challenge import (KEYS,STEP,TICKS,HOME,MODE,HD_KEYS,HD_TICKS,s,World,native,
                                   script,install,seal,check,feedback,reader,optical,eye)
import phase4_side_return as channel
import phase4_split_direction as fusion
from phase4_recovery_hold import observed

ORDERS = (
    (1,1,1,0,0,0,2,2,2,2,-1,-1,-1,0),
    (2,2,2,2,2,0,0,0,0,0,-2,-2,-2,-2),
    (1,1,1,1,1,0,0,0,0,0,-1,-1,-1,-1),
    (2,2,2,0,0,0,1,1,1,1,-2,-2,-2,0),
)


def trajectory(order):
    with patch.object(base,'ORDERS',ORDERS):
        return iter(list(base.trajectory(order)))


class Trial(base.Trial):
    def challenge(self):
        with patch.object(base,'ORDERS',ORDERS):
            super().challenge()

    def passive(self,i,a):
        # Reuse the original causal wide read. Retain no images from a later checkpoint.
        results = []
        original = channel.optical
        def capture(frames,u):
            v = original(frames,u)
            results.append(v)
            return v
        with patch.object(channel,'optical',capture):
            super().passive(i,a)
        d = self.data
        hd = []
        for j,key in enumerate(HD_KEYS[:i],1):
            row = d[key]
            check(d[KEYS[j]]['instant']['stamp']==row['stamp'] and
                  row['digest']==row['bank']['images'][-1],'unsynchronised pair')
            hd.append(fusion.sample(row['digest'],row['bank']['steps'][0]))
        check(len(results)==1 and self.field_state()==a and row['steps']==a.tick,'changed observation')
        action = row['event']['reply']['current']['measurement']['action']
        if action=='would_pull':
            check(observed(row['event'])[0]==action,'unsupported original request')
        row['split'] = fusion.assess(results[0],hd,action)
        check(self.field_state()==a and self.snapshot().tick==a.tick,'motion during paired read')


def worker(out,lua,port,jobs):
    with patch.object(native.prior,'Trial',Trial),patch.object(s,'World',World):
        return native.worker(out,lua,port,jobs)
