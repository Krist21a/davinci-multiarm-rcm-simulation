"""Paired fixed-field measurements in an image-only worker without actuator access."""
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

if __name__=='__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('vision','learn')]

import phase4_return_corroboration as support
from phase4_return_reader import META,FIELDS,fingerprint,require


def evaluate(raw):
    original = support.baseline.evaluate(raw)
    frames = [tuple(raw[k+str(i)] for k in FIELDS) for i in range(3)]
    geometry = {k:raw[k] for k in META[:-1]}
    dense = support.resample(frames,geometry,raw['xyz'],original)
    require(original['images']==dense['images'] and original['screen']==dense['screen'])
    return dict(dense,choice=support.inspect(dense),without_lip=dense['choice'],original=original)


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        print(json.dumps(evaluate(raw),allow_nan=False))
