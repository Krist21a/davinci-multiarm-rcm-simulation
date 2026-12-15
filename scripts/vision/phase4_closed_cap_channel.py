"""Register the lower silhouette inside the restricted closed WORK worker."""
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_closed_cap as sensor

previous = sensor.original.original
work = previous.work
FIT = Path(__file__).resolve().parents[2]/'validation/task/phase4_closed_cap_v1/fit.json'
PIN = '1debab1be75fe0d12a8763301234edca82dca22bc1eb0ab4445ca92b38402f43'


def calibration():
    raw = FIT.read_bytes()
    work.check(sha256(raw).hexdigest()==PIN)
    result = json.loads(raw)
    work.check(result['passed'] and len(result['coefficients'])==7)
    return result['coefficients']


@contextmanager
def channel(offsets,fit):
    with patch.object(work,'__file__',__file__),work.channel(offsets,fit) as reader:
        yield reader


if __name__=='__main__':
    geometry = previous.calibration()
    tool = partial(sensor.tool,coefficients=calibration())
    with patch.object(previous.sensor,'tool',tool), \
            patch.object(work,'observe',lambda arrays,constants:previous.sensor.observe(
                arrays,previous.previous.BASE(arrays,constants),geometry)):
        work.worker()
