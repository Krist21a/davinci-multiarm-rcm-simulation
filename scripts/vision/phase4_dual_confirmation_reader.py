"""Five optical frames only. Arrival, parked HD and wide, current HD and wide."""
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

if __name__=='__main__':
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k) for k in ('vision','learn')]
import phase4_global_change as change
import phase4_global_uncertainty as interval


def read(raw,radii):
    change.require(len(raw.files)==17 and len(radii)==3 and all(
        type(v) is float and np.isfinite(v) and v>0 for v in radii))
    data = change.evaluate(raw)
    item, = data['observations']
    values = {s:item['results'][s]['mm'] for s in interval.SOURCES}
    check = interval.screen(values,dict(zip(interval.SOURCES,radii,strict=True)))
    return dict(images=data['images'],measurements=item['results'],missing=item['missing'],
                ms=item['ms'],uncertainty=check,authority=False)


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        print(json.dumps(read(raw,list(map(float,sys.argv[1:]))),allow_nan=False))
