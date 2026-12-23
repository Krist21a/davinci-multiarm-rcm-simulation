"""Score sealed burst predictions with the actuator API's native float type."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_optical_bursts_audit as audit
from phase4_optical_bursts_audit import check,sha,read,lock,emit,SLOTS


def native(travel):
    check(type(travel) is np.ndarray and travel.shape==(2,) and travel.dtype==np.float64
          and np.isfinite(travel).all(),'invalid travel vector')
    pair = tuple(map(float,travel))
    check(np.asarray(pair).tobytes()==travel.tobytes(),'lossy receipt')
    return pair


def score(pin):
    p,trial = audit.REPORT,audit.trial
    cfg = read(p/'start.json')
    scorer = sha(Path(__file__))
    def verify():
        check(pin==sha(p/'lock.json') and cfg==audit.plan(cfg['physical']) and
              lock(p)==read(p/'lock.json') and not (p/'scores.json').exists() and
              sha(Path(__file__))==scorer,'changed seal, scorer or repeated grade')
    verify()
    raw = read(p/'predictions.json')
    files = read(trial.OUT/'lock.json')
    batch = read(trial.OUT/'registration.json')
    original = audit.task.readback
    def readback(initial,u,travel,actual):
        return original(initial,u,native(travel),actual)
    with patch.object(audit.task,'readback',readback):
        rows = {n:audit.compare(n,raw[n],batch,files) for n in SLOTS}
    result = audit.summarize(rows)
    verify()
    emit(p/'scores.json',rows)
    emit(p/'summary.json',dict(result,lock=pin,scores=sha(p/'scores.json'),scorer=scorer))
    print(result,flush=True)
    print('seal',sha(p/'summary.json'),flush=True)


if __name__=='__main__':
    check(len(sys.argv)==3 and sys.argv[1]=='--score','supply optical seal')
    score(sys.argv[2])
