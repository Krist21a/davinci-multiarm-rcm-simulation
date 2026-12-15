"""Closed WORK registration in the existing restricted image process."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_work_channel as work
import phase4_closed_profile as sensor

PROFILE = Path(__file__).resolve().parents[2]/'validation/task/phase4_closed_profile_v1/profile.json'
PIN = 'a22eb960fe1eaf505802cc8a11f08a9c08947ba9bd3568434e870370bd2c1056'
BASE = work.observe


def calibration():
    raw = PROFILE.read_bytes()
    work.check(sha256(raw).hexdigest()==PIN)
    return json.loads(raw)


def observe(inputs,constants,profile):
    return sensor.observe(inputs,BASE(inputs,constants),profile)


@contextmanager
def channel(offsets,fit):
    with patch.object(work,'__file__',__file__),work.channel(offsets,fit) as reader:
        yield reader


if __name__=='__main__':
    fixed = calibration()
    with patch.object(work,'observe',lambda inputs,constants:observe(inputs,constants,fixed)):
        work.worker()
