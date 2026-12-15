"""Open shutter: keep the old optical profile and add the broader field of depth rays."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_open_surface_channel as previous
import phase4_open_flank_surface as sensor

FIT = Path(__file__).resolve().parents[2]/'validation/task/phase4_open_flank_surface_v1/fit.json'
PIN = '31442b36694ffd51f7e07fb9085c048ed29e5cb9b3a4bd6b3974074a02b87fc0'
work = previous.work


def calibration():
    raw = FIT.read_bytes()
    work.check(sha256(raw).hexdigest()==PIN)
    fit = json.loads(raw)
    work.check(fit['passed'] and abs(fit['bias_mm'])<.05)
    return previous.sequence.closed.original.calibration(),fit['bias_mm']


@contextmanager
def channel(offsets,fit):
    with patch.object(work,'__file__',__file__),work.channel(offsets,fit) as reader:
        yield reader


if __name__=='__main__':
    fixed = calibration()
    with patch.object(sensor.original,'fit',sensor.fit),patch.object(
            work,'observe',lambda inputs,constants:previous.observe(inputs,constants,fixed)):
        work.worker()
