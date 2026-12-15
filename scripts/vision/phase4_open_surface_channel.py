"""Restricted open-shutter measurement using the frozen optical profiles."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_work_sequence as sequence
import phase4_open_surface as sensor

work = sequence.work
FIT = Path(__file__).resolve().parents[2]/'validation/task/phase4_open_surface_v1/fit.json'
PIN = '94856a6e9d6fc1197c50fc4b4f44ae2dc8c268a01bc61cb451a16857823cbf96'


def calibration():
    raw = FIT.read_bytes()
    work.check(sha256(raw).hexdigest()==PIN)
    fit = json.loads(raw)
    work.check(fit['passed'] and abs(fit['bias_mm'])<.05)
    return sequence.closed.original.calibration(),fit['bias_mm']


def observe(inputs,constants,fixed):
    geometry,bias = fixed
    base = sequence.observe(inputs,constants,geometry)
    work.check(base['mode']=='open')
    current = sensor.observe(inputs,base['distance'],geometry,bias)
    return dict(base,material=current)


@contextmanager
def channel(offsets,fit):
    with patch.object(work,'__file__',__file__),work.channel(offsets,fit) as reader:
        yield reader


if __name__=='__main__':
    fixed = calibration()
    with patch.object(work,'observe',lambda inputs,constants:observe(inputs,constants,fixed)):
        work.worker()
