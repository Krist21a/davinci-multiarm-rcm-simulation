"""Keep v1's pre-inference interruption intact. Verify the optical process before registration."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_hold_alignment as original
from phase4_hold_alignment import (ROOT,HOME,DATA,sha,read,check,io,sensor,worker,SHAPE,transmit,axes,
                                    NAMES,KEYS,summarize)

ID = 'phase4_hold_alignment_v2'
OUT = DATA/ID
FIRST = original.OUT
PROOF = '841d03383e589d485da4cadb15bb2c9476c6ecd811c19d3c880d91584dcab970'
WORKER = ROOT/'scripts/learn/phase4_hold_alignment_worker_v2.py'
setup = original.registration


def registration():
    with patch.object(original,'WORKER',ROOT/'scripts/learn/phase4_hold_alignment_worker.py'),patch.object(
            original,'ID',FIRST.name):
        plan = setup()
    check(list(FIRST.iterdir())==[FIRST/'start.json'] and sha(FIRST/'start.json')==PROOF
          and plan==read(FIRST/'start.json') and SHAPE==worker.native.SHAPE,'changed interrupted run')
    plan['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in (Path(__file__),WORKER)})
    return dict(plan,id=ID,interrupted=PROOF,change='Provide the native worker shape during warmup. '
                'V1 stopped with NameError before ready. No input or optical result. Same design.')


def check_worker():
    blank = np.zeros((*SHAPE,3),np.uint8),np.zeros(SHAPE,np.float32)
    with patch.multiple(io,RGB=(*SHAPE,3),DEPTH=SHAPE,send=transmit),io.channel(sensor.ADAPTER.v.optical.PY,WORKER) as ask:
        for i in range(len(KEYS)):
            axes(i)
            result = ask(i,(blank,blank))
            check(result['alignment']==i and result['measurement']['action']=='missing'
                  and result['current'] is None and not result['facts']['lifted'],'invalid blank control')


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        registration()
        check_worker()
        print('verified',ID,len(KEYS),flush=True)
    else:
        with patch.multiple(original,registration=registration,OUT=OUT,WORKER=WORKER):
            if sys.argv[1:]==['--predict']:
                original.predict()
            else:
                check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --check, --predict or --score PIN')
                original.score(sys.argv[2])
