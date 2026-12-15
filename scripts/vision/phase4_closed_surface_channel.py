"""Restrict the closed surface diagnostic to a WORK image and its fixed calibration."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_closed_channel as previous
import phase4_closed_surface as sensor

GEOMETRY = Path(__file__).resolve().parents[2]/'validation/task/phase4_closed_surface_v1/geometry.json'
PIN = '8473e05136e00ecdcdd2e1a85c11789748cb424f7c2d7d7badfe9474963f7a5f'
work = previous.work


def calibration():
    raw = GEOMETRY.read_bytes()
    work.check(sha256(raw).hexdigest()==PIN)
    return json.loads(raw)


@contextmanager
def channel(offsets,fit):
    with patch.object(work,'__file__',__file__),work.channel(offsets,fit) as reader:
        yield reader


if __name__=='__main__':
    fixed = calibration()
    with patch.object(work,'observe',lambda arrays,constants:sensor.observe(
            arrays,previous.BASE(arrays,constants),fixed)):
        work.worker()
