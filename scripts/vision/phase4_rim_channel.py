"""Keep the isolated open profile bridge and add current optical wall support."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_blade_channel as original
import phase4_rim_profile as sensor

GEOMETRY = Path(__file__).resolve().parents[2]/'validation/task/phase4_rim_profile_v1/geometry.json'
PIN = '211b19d22f6b767e004c698dfbbdb3d99363c9907580d01f7c2be5da5a3740f1'
work = original.previous.work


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
    with patch.object(original,'sensor',sensor), patch.object(
            work,'observe',lambda inputs,constants:original.observe(inputs,constants,fixed)):
        work.worker()
