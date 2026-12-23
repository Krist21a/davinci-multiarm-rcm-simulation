"""Isolated stationary dual-view reader. No trial names, poses or intervention levels."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if __name__=='__main__':
    sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('vision','learn')]

import phase4_global_change as separation
import phase4_global_uncertainty as bounds
import phase4_tooth_flow as native
import phase4_uneven_reader as direction
from phase4_global_change import FIELDS,require

SPEC = ROOT/'config/task/phase4_tooth_request_v1.json'
PIN = 'dc2b874024f12324d75b477ab2bdc82c43f45e9203974aab754f587294862266'
KEYS = ['axis','stations',*['ref_'+k for k in FIELDS],
        *[f'{view}_{i}_{k}' for i in range(3) for view in ('hd','wide') for k in FIELDS]]


def calibration():
    b = SPEC.read_bytes()
    require(sha256(b).hexdigest()==PIN)
    cfg = json.loads(b)
    return cfg['gains'],cfg['radii']


def evaluate(raw):
    require(raw.files==KEYS)
    gains,radii = calibration()
    stream = separation.evaluate(raw)
    ids = stream['images']
    require(len(set(ids))==len(ids)==7 and len(stream['observations'])==2 and stream['authority'] is False)
    measures,checks,patches = [],[],[]
    def surface(i):
        return native.surface(tuple(raw[f'hd_{i}_{k}'] for k in FIELDS))
    park = surface(0)
    for j,item in enumerate(stream['observations']):
        require(item['missing']==4)
        channels = {k:item['results'][k] for k in direction.SOURCES}
        measures.append(dict(images=ids[:3]+ids[3+2*j:5+2*j],channels=channels))
        checks.append(bounds.screen(direction.measure(channels),radii))
        patches.append(native.measure(park,surface(j+1),raw['axis']))
    broad = direction.forecast(measures,gains)
    estimate = native.substitute(broad,patches)
    return dict(images=ids,samples=measures,intervals=checks,patches=patches,wide=broad,
                estimate=estimate,authority=False)


if __name__=='__main__':
    with np.load(BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as data:
        print(json.dumps(evaluate(data),allow_nan=False))
