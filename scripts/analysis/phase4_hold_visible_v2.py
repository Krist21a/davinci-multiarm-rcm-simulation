"""Bind the calibrated optical shape before sampling a training patch."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_hold_visible as prior
from phase4_hold_visible import (ROOT,HOME,DATA,TRAIN,training,old,SHAPE,COLS,RADIUS,check,sha,read,emit,
                                  delta,summarize,FAILED)

ID = 'phase4_hold_visible_v2'
OUT = DATA/ID
STOP = 'e8375f5a13722a5b6e4b8c22cabe15f63fcb21920d0d9dd673c7dfaedfa1b270'


def registration():
    plan = prior.registration()
    check(list(prior.OUT.iterdir())==[prior.OUT/'start.json'] and sha(prior.OUT/'start.json')==STOP
          and read(prior.OUT/'start.json')==plan,'unexpected prior input')
    plan['files'][Path(__file__).relative_to(ROOT).as_posix()] = sha(Path(__file__))
    return dict(plan,id=ID,interrupted=STOP,change='Supply the registered camera module to the patch '
                'sampler. The earlier fit stopped at the first shape check, before any patch or weight. '
                'Keep every training input, target, visibility check and acceptance rule.')


def family(name,group,background):
    with patch.object(prior,'worker',old.worker,create=True),patch.multiple(
            old,COLS=COLS,SHAPE=SHAPE,patches=prior.visible):
        return old.family(name,group,background)


def profile(total,count):
    with patch.object(old,'SHAPE',SHAPE):
        return old.profile(total,count)


def run(write):
    plan = registration()
    groups,_,_ = training.setup(TRAIN)
    rgb = delta.dictionary(TRAIN/'dictionary')[0][0]
    if write:
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',plan)
    total,count = np.zeros(SHAPE),np.zeros(SHAPE[:2],int)
    scores = {}
    for name,group in groups.items():
        patches,used = family(name,group,rgb)
        scores[name] = used.tolist()
        total += patches
        count += used
        if not write:
            check(used.min()>0 and patches.shape==SHAPE,'invalid real patch')
            print('verified',ID,name,scores[name],flush=True)
            return
        if len(scores)%8==0:
            print('training',len(scores),flush=True)
    check(plan==registration(),'changed inputs')
    report = summarize(scores)
    emit(OUT/'profile.json',profile(total,count))
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(report,start=sha(OUT/'start.json'),profile=sha(OUT/'profile.json'),
                                 scores=sha(OUT/'scores.json')))
    print(count.tolist(),flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    check(sys.argv[1:] in (['--check'],['--fit']),'expected --check or --fit')
    run(sys.argv[1:]==['--fit'])
