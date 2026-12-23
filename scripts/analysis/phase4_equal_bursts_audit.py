"""Replay exposure decisions and reconstruct the revised paired displacements independently."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_optical_bursts_v3 as trial
import phase4_optical_bursts_audit as audit
from phase4_burst_receipts import score
from run_phase4_optical_bursts_v3 import check,task,allocate


def sequence(pred,mode,error):
    check(mode=='independent' and error=='nominal' and pred['authority'] is False,'wrong request')
    left,right = pred['mm']
    finish = np.array([left,right-.1])
    first = np.array([left,right])*.4
    end = np.full(2,.30)
    stages = (first,finish-first-end,end)
    counts = (12,12,9)
    steps = [(task.TICKS[k+1]+2*i,*list(delta/n)) for k,(n,delta) in
             enumerate(zip(counts,stages,strict=True)) for i in range(n)]
    values = np.array(steps)[:,1:]
    check(values.shape==(33,2) and np.isfinite(values).all() and
          (values>0.).all() and (values<=.05+1.e-15).all() and max(finish)<=1.5 and
          np.allclose(values.sum(axis=0),pred['moves'][mode],rtol=0.,atol=1.e-12),
          'different equal terminal reserve')
    return steps


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1] in ('--predict','--score'),'supply live or optical seal')
    with (patch.multiple(audit,trial=trial,REPORT=trial.REPORT,task=task,sequence=sequence),
          patch.object(task.original,'steps',allocate.steps)):
        (audit.predict if sys.argv[1]=='--predict' else score)(sys.argv[2])
