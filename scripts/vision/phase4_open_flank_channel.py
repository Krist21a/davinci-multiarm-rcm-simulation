"""Isolated WORK reader with fixed optical calibration and two-sided depth support."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

if __name__ == '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_open_channel as prior
import phase4_open_flanks as sensor

GEOMETRY = Path(__file__).resolve().parents[2]/'validation/task/phase4_open_flanks_v1/geometry.json'
PIN = '200f4388d1f54c932c9682f93d2513ca0d3043a2bc3566e671c82b1a57b1c3dd'


def calibration():
    raw = GEOMETRY.read_bytes()
    prior.work.check(sha256(raw).hexdigest()==PIN)
    return json.loads(raw)


@contextmanager
def channel(offsets,fit):
    with patch.object(prior.work,'__file__',__file__),prior.work.channel(offsets,fit) as reader:
        yield reader


if __name__ == '__main__':
    fixed = calibration()
    with patch.object(prior,'ranging',sensor), patch.object(
            prior.work,'observe',lambda inputs,constants:prior.observe(inputs,constants,fixed)):
        prior.work.worker()
