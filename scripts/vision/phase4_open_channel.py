"""Combine closed WORK registration and an open, image-only fixed-edge distance."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase4_work_channel as work
import phase4_open_distance_v2 as ranging

GEOMETRY = Path(__file__).resolve().parents[2]/'validation/task/phase4_open_distance_v2/geometry.json'
PIN = 'a5e502f50bb9cf84a5bc5e12c3209c7e3920d17c8a4176a4b7ce747412bb3b23'
BASE = work.observe


def calibration():
    raw = GEOMETRY.read_bytes()
    work.check(sha256(raw).hexdigest() == PIN)
    return json.loads(raw)


def observe(inputs,constants,geometry):
    result = BASE(inputs,constants)
    if result['jaw'] == 'open':
        reading = ranging.observe(*inputs,constants[0],geometry)
        work.check(reading['observed'] and reading['tip_m'] == result['tip_m']
                   and all(result[k] is None for k in ('chart','landmark','front_m')))
        result['distance'] = reading
    return result


@contextmanager
def channel(offsets,fit):
    with patch.object(work,'__file__',__file__),work.channel(offsets,fit) as reader:
        yield reader


if __name__ == '__main__':
    # Load only the fixed calibration before the worker's I/O restriction.
    fixed = calibration()
    with patch.object(work,'observe',lambda inputs,constants:observe(inputs,constants,fixed)):
        work.worker()
