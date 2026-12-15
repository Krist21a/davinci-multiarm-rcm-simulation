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

import phase4_closed_arc as arc
from phase4_closed_arc import cap as sensor

previous = sensor.original.original
work = previous.work
FIT = Path(__file__).resolve().parents[2]/'validation/task/phase4_closed_arc_v1/fit.json'
PIN = '22a7578d28d6bab56935a902c2c0585cf18e1e64d970079683502a677f60d248'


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
    with patch.object(sensor,'boundary',arc.boundary),patch.object(previous.sensor,'tool',tool), \
            patch.object(work,'observe',lambda arrays,constants:previous.sensor.observe(
                arrays,previous.previous.BASE(arrays,constants),geometry)):
        work.worker()
