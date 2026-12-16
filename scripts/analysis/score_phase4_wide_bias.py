"""Score the sealed projection observations with the missing json import supplied."""
import argparse
import json
from pathlib import Path
from types import FunctionType

import phase4_wide_bias as trial
from phase4_wide_bias import load,sha,emit,require

PIN = 'dcf4c29d61b5665def22669331d9f7afd08f04426cc8c3e9fe1ff5667580010a'
LOCK = '5a6ad965bb0fb538cb32e2724188cc79a77b951a3bdad988d00a1005c47bc48a'


def repair(root,out,control):
    require(sha(Path(trial.__file__)) == PIN and sha(out/'lock.json') == LOCK
            and not (out/'summary.json').exists() and not (out/'offsets.json').exists(),'changed input')
    fn = trial.score
    score = FunctionType(fn.__code__,dict(fn.__globals__,json=json))
    emit(out/'score_start.json',dict(source=PIN,lock=LOCK,scorer=sha(Path(__file__)),
         error='NameError: json at pre-score registration check. No score files written.',
         change='Supply the standard library json module to the same scoring function. '
                'Keep all sealed positions, comparisons, scores and refusal rules unchanged.'))
    score(root,out,control,LOCK)
    emit(out/'score_finish.json',dict(start=sha(out/'score_start.json'),summary=sha(out/'summary.json'),
         offsets=sha(out/'offsets.json'),lock=sha(out/'lock.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--control',type=Path,required=True)
    args = parser.parse_args()
    repair(args.root,args.out,args.control)
