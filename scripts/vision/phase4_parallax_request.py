"""One depth frame and a previously observed chart. No fixture, support, labels or slot."""
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if __name__=='__main__':
    sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('vision','learn')]

import phase4_parallax_edge as model
from phase4_parallax_rays import predict


def calibration():
    def config(path):
        return json.loads((ROOT/'config'/path).read_bytes())
    arm, = [a for a in config('instruments/rcm_config.json') if a['arm']=='ecm']
    return arm,np.asarray(config('endoscope/ecm_plan.json')['camera_frame_world'])


def request(z,axes):
    model.require(np.shape(axes)==(3,3) and z.shape==model.SIZE[::-1] and z.dtype==np.float32
                  and np.isfinite(z).all() and (z>=0.).all())
    chart = model.lines(*axes)
    with patch.object(model,'predict',predict):
        proposals = model.evaluate(z,chart,*calibration(),list(model.grid(1)))
    selected = model.ranked(proposals)
    model.require(selected is not None and selected['worst_mm']>0.)
    row = proposals['readings'][selected['index']]
    model.require(row['margin']>=64.)
    return dict(initial=proposals['initial'],route=model.excursion(row['q']),selected=selected,
                predicted=row['edge'],margin=row['margin'],count=len(proposals['readings']),
                missing=sum(r['edge'] is None for r in proposals['readings']))


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as raw:
        model.require(raw.files==['z','axes'])
        depth,axes = raw['z'],raw['axes']
    start = perf_counter_ns()
    result = request(depth,axes)
    print(json.dumps(dict(result=result,ms=(perf_counter_ns()-start)*1.e-6),allow_nan=False))
