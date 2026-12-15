"""Apply the second metal strip inside the restricted closed WORK worker."""
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_closed_span as sensor
from phase4_closed_span import depth

previous = depth.original.original
work = previous.work
FIT = Path(__file__).resolve().parents[2]/'validation/task/phase4_closed_span_v1/fit.json'
PIN = '6030bbcfde5c278f09a5b86814bd742df772193936db3c5775bd871af2716efb'


def calibration():
    raw = FIT.read_bytes()
    work.check(sha256(raw).hexdigest()==PIN)
    result = json.loads(raw)
    work.check(result['passed'] and len(result['coefficients'])==8)
    return result['coefficients']


@contextmanager
def channel(offsets,fit):
    with patch.object(work,'__file__',__file__),work.channel(offsets,fit) as reader:
        yield reader


if __name__=='__main__':
    geometry = previous.calibration()
    tool = partial(depth.tool,coefficients=calibration())
    with patch.object(depth,'strip',sensor.strip),patch.object(previous.sensor,'tool',tool), \
            patch.object(work,'observe',lambda arrays,constants:previous.sensor.observe(
                arrays,previous.previous.BASE(arrays,constants),geometry)):
        work.worker()
