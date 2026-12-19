"""Right-side approach comparison during a passive closed-cutter fixture."""
from unittest.mock import patch

import phase4_bank_stress as baseline
from phase4_bank_stress import (KEYS,TICKS,HOME,MODE,HD_KEYS,HD_TICKS,s,World,native,stage,script,
                               install,seal,check,reader,optical,eye,fusion,prior,LIMIT)

ORDERS = ()
STEP = .0000125


def trajectory(order):
    check(tuple(order) in ORDERS and len(order)==14,'unregistered right path')
    count = spent = 0
    for value in order:
        check(type(value) is int and abs(value)<=4,'excessive right increment')
        count += value
        spent += abs(value)
        check(abs(count)<=20 and spent<=48,'outside right fixture')
        yield 1,[0.,-count/80000.]


def fixture():
    return patch.multiple(baseline,trajectory=trajectory,ORDERS=ORDERS)


def feedback(initial,u,travel,actual):
    with fixture():
        return baseline.feedback(initial,u,travel,actual)


class Trial(baseline.Trial):
    def challenge(self):
        with fixture():
            super().challenge()


def worker(out,lua,port,jobs):
    with patch.object(native.prior,'Trial',Trial),patch.object(s,'World',World):
        return native.worker(out,lua,port,jobs)
