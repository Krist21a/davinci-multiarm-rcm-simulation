"""Fit only the missing inner column. No labels for the partially occluded outer column."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase4_hold_templates as old
from phase4_hold_templates import (ROOT,HOME,DATA,check,emit,sha,read,training,TRAIN,delta,
                                    RADIUS,ROWS)

ID = 'phase4_hold_visible_v1'
OUT = DATA/ID
COLS = (14,)
SHAPE = (4,1,2*RADIUS+1,2*RADIUS+1)
FIRST = 'e6bcb82c3d1d8d1352d63b27a2633e7da18e10e709bed2b05bda083b708fbb63'
FAILED = old.OUT
prior = old.registration
extract = old.patches


def visible(mask,uv):
    check(mask.shape==worker.native.SHAPE and mask.dtype==bool and uv.shape==(4,1,2)
          and np.isfinite(uv).all() and (uv>=RADIUS).all()
          and (uv<=np.asarray(mask.shape[::-1])-1-RADIUS).all(),'missing training margin')
    ix,iy = np.rint(uv).astype(int).transpose(2,0,1)
    visible = mask[iy,ix]
    y,x = np.mgrid[-RADIUS:RADIUS+1,-RADIUS:RADIUS+1]
    yy = uv[:,:,1,None,None]+y
    xx = uv[:,:,0,None,None]+x
    samples = old.map_coordinates(mask.astype(float),(yy,xx),order=1,mode='constant',cval=-1.)
    check(samples.shape==SHAPE and samples.min()>=0. and samples.max()<=1.+1.e-12,'truncated patch')
    return samples*visible[:,:,None,None],visible


def first():
    groups = training.pilot.inventory(read(training.PLAN),'train')
    hits = []
    def measured(mask,uv):
        data,valid = extract(mask,uv)
        hits.append(valid.copy())
        return data,valid
    with patch.object(old,'patches',measured):
        try:
            old.family('family_000',groups['family_000'],delta.dictionary(TRAIN/'dictionary')[0][0])
        except ValueError as exc:
            check(str(exc)=='inadequate training coverage','wrong failure')
    counts = np.sum(hits,axis=0).tolist()
    check(len(hits)==40 and counts==[[40,40],[30,40],[0,40],[0,40]],'not the same interrupted fit')
    return counts


def registration():
    with patch.multiple(old,OUT=FAILED,COLS=(1,14),SHAPE=(4,2,*SHAPE[2:]),patches=extract):
        plan = prior()
        check(list(FAILED.iterdir())==[FAILED/'start.json'] and sha(FAILED/'start.json')==FIRST
              and plan==read(FAILED/'start.json'),'changed failed design')
        counts = first()
    files = {p.relative_to(ROOT).as_posix():sha(p) for p in (Path(__file__),Path(old.__file__))}
    plan['files'].update(files)
    return dict(plan,id=ID,shape=list(SHAPE),columns=list(COLS),failed_start=FIRST,first_counts=counts,
                design='The original dual-column fit stopped before publishing weights. Two outer '
                       'points have zero visible centre pixels in the first training family. Keep '
                       'the existing outer-column detector and all its quality checks. Fit only the '
                       'failed inner column 14 with four rows. Same 48 training families and all 1920 '
                       'authenticated RGB frames, same face test, same complete per-family coverage '
                       'and both-class requirements for every trained point. Only mean mask templates, '
                       'no positions or motion information. Training only. No qualification or control.')


def summarize(scores):
    check(list(scores)==[f'family_{i:03d}' for i in range(48)],'different training groups')
    counts = np.asarray(list(scores.values()))
    check(counts.shape==(48,4,1) and counts.dtype.kind=='i' and np.all((counts>0)&(counts<=40)),
          'incomplete training support')
    return dict(families=48,episodes=384,frames=1920,used=counts.sum(0).tolist(),
                authority=False,qualification=False,new_families=0)


def fit():
    with patch.multiple(old,OUT=OUT,COLS=COLS,SHAPE=SHAPE,patches=visible,registration=registration,
                        summarize=summarize):
        old.fit()


if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        plan = registration()
        print('verified',ID,plan['first_counts'],flush=True)
    else:
        check(sys.argv[1:]==['--fit'],'expected --check or --fit')
        fit()
