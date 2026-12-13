"""Bind a completed narrow camera cohort to the pre-acquisition model before prediction."""
import argparse
from pathlib import Path

import phase4_narrow_models as learner
from phase4_narrow_predict import ROOT,PIN,check,cohorts,sha,read,lock_group


def bind(raw,split,model):
    parent = learner.bundle(model,{'calibration':'fit','evaluation':'selected'}[split])
    start = raw/(split+'.start.json')
    reg = read(start)
    receipt = read(raw/(split+'.finish.json'))
    check(reg==dict(schedule=PIN,model=sha(model),predecessors=parent['audits'],
                    families=cohorts()[split],runner=sha(ROOT/'scripts/task/run_phase4_narrow_cohort.py'),
                    sources=learner.sources()),'cohort was not collected with these models')
    prev = PIN
    for i in reg['families']:
        f = raw/split/f'family_{i:03d}'/'acquired.json'
        obj = read(f)
        check(obj['split']==split and obj['schedule']==PIN and obj['previous']==prev
              and obj['family']==i and obj['complete'],'incomplete or reordered cohort')
        prev = sha(f)
    check(receipt==dict(start=sha(start),chain=prev),'changed release')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    p.add_argument('split',choices=('calibration','evaluation'))
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    bind(a.raw,a.split,a.model)
    print(lock_group(a.raw,a.out,a.split,a.model))
