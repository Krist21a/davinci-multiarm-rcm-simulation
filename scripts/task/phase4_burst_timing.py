"""An independent stationary tick after each protected grasper action group."""
from contextlib import contextmanager
from unittest.mock import patch

import phase4_optical_bursts as original
from phase4_optical_bursts import (BEGIN,EPOCHS,Trial,confirmation,paired,channel,dual,drive,clock,
                                   readback,check,optical_input,decision,camera)
from phase4_reacquire import steps as prescription

TICKS = (414,415,440,465,484,485)


def steps(plan):
    base = prescription(plan)
    rows = []
    for i,(a,b) in enumerate(zip(BEGIN[:-1],BEGIN[1:],strict=True)):
        first,last = TICKS[i+1],TICKS[i+2]
        check(last==first+2*(b-a)+1,'missing post-motion tick')
        rows.extend((first+2*j,pair) for j,(_,pair) in enumerate(base[a:b]))
    check(len(rows)==len(base)==33 and all(v==w for (_,v),(_,w) in zip(rows,base,strict=True)),
          'changed dose or count')
    return rows


@contextmanager
def fresh():
    with patch.multiple(original,TICKS=TICKS,steps=steps):
        yield
