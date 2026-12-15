"""Isolate the fixed open blade profile and the unchanged closed WORK observer."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_open_channel as previous
import phase4_blade_profile as sensor

GEOMETRY = Path(__file__).resolve().parents[2]/'validation/task/phase4_blade_profile_v1/geometry.json'
PIN = '3bc4a8e5e6e7d96ff04a04736518a1b9574be9172a00885f7d7235ceb0f507b3'


def calibration():
    raw = GEOMETRY.read_bytes()
    previous.work.check(sha256(raw).hexdigest()==PIN)
    return json.loads(raw)


def observe(inputs,constants,geometry):
    result = previous.BASE(inputs,constants)
    if result['jaw']=='open':
        current = sensor.observe(*inputs,constants[0],geometry)
        previous.work.check(current['observed'] and current['rough_m']==result['tip_m']
                            and all(result[k] is None for k in ('chart','front_m','landmark')))
        result.update(tip_m=current['tip_m'],distance=current)
    return result


@contextmanager
def channel(offsets,fit):
    with patch.object(previous.work,'__file__',__file__),previous.work.channel(offsets,fit) as reader:
        yield reader


if __name__=='__main__':
    fixed = calibration()
    with patch.object(previous.work,'observe',lambda inputs,constants:observe(inputs,constants,fixed)):
        previous.work.worker()
