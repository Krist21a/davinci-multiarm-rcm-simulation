"""Isolated, fixed-edge-only direction measurement. No blade, endpoint or command output."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_closed_surface_channel as surface

work = surface.work


def direction(inputs,geometry):
    sensor = surface.sensor
    ref = sensor.datum(*inputs,36)
    _,axes,half,error = sensor.reference_frame(inputs,ref,geometry['rim'],geometry['bearing'])
    return dict(axes=axes.tolist(),half_mm=float(half),depth_check_mm=error)


@contextmanager
def channel(offsets,fit):
    with patch.object(work,'__file__',__file__),work.channel(offsets,fit) as reader:
        yield reader


if __name__=='__main__':
    geometry = surface.calibration()
    with patch.object(work,'observe',lambda inputs,constants:direction(inputs,geometry)):
        work.worker()
