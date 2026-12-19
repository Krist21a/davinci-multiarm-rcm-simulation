"""Apply the three frozen progress rules to every available prefix of a wide RGB-D stream."""
from io import BytesIO
import json
from pathlib import Path
import sys
import numpy as np

if __name__=='__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/d) for d in ('vision','learn')]

import phase4_return_fraction as progress
from phase4_return_fraction import baseline,eye

PAIRS = baseline.PAIRS
METHODS = ('original',*progress.METHODS)


def assess(ids,pairs,components):
    if len(ids)==3:
        first = baseline.classify(ids,pairs)
        return dict(original=first,progress={},labels={m:first['state'] for m in progress.METHODS})
    return progress.assess(ids,pairs,components)


def evaluate(raw):
    result = baseline.evaluate(raw)
    ids = [v['digest'] for v in result['images']]
    components = [eye.components(tuple(raw[f'{name}_{i}'] for name in ('rgb','depth','valid')))
                  for i in range(len(ids))]
    observed = [assess(ids[:n],[p for p in result['pairs'] if p['j']<n],components[:n])
                for n in range(3,len(ids)+1)]
    eye.require([r['original'] for r in observed]==result['assessments'])
    return dict(result,assessments=observed)


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        print(json.dumps(evaluate(raw),allow_nan=False))
