"""One closed-cutter calibration path from the preselected contact comparison."""
from unittest.mock import patch

import phase4_bank_stress as baseline
from phase4_bank_stress import (KEYS,TICKS,HOME,MODE,HD_KEYS,HD_TICKS,s,World,native,stage,
                               script,install,seal,check,reader,optical,eye,fusion,prior)

ORDER = (3,3,2,2,1,1,0,0,-2,-2,-2,-2,-2,-2)
ORDERS = (ORDER,)*4
STEP = .0000125
LIMIT = .00015


def trajectory(order):
    check(tuple(order)==ORDER and all(type(i) is int for i in order),'wrong cadence')
    amount = total = 0
    for value in order:
        amount += value
        total += abs(value)
        check(0<=amount<=12 and total<=24 and abs(value)<=3,'excessive motion')
        yield 0,[amount/80000.,0.]


def feedback(initial,u,travel,actual):
    with patch.multiple(baseline,trajectory=trajectory,ORDERS=ORDERS,LIMIT=LIMIT):
        return baseline.feedback(initial,u,travel,actual)


class Trial(baseline.Trial):
    def challenge(self):
        with patch.multiple(baseline,trajectory=trajectory,ORDERS=ORDERS,LIMIT=LIMIT):
            super().challenge()


def worker(out,lua,port,jobs):
    with patch.object(native.prior,'Trial',Trial),patch.object(s,'World',World):
        return native.worker(out,lua,port,jobs)
