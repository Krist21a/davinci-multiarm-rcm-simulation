"""Camera-local progress discrepancy measurement. Never returns a cutting or withdrawal command."""
from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_work_channel as work
import phase4_optical_tip_v2 as sensor
import phase4_work_window as window

check = work.check


def distance(a,b):
    p,q = np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    check(p.shape == q.shape == (3,) and np.isfinite([p,q]).all())
    return float(np.linalg.norm(p-q)*1000.)


def measure(inputs,constants,compact):
    arrays = tuple(window.Window(a) for a in inputs) if compact else inputs
    item = sensor.estimate(*arrays,constants[0])
    check(item.get('jaw') in ('open','closed') and 'tip_m' in item)
    if item['jaw'] == 'open':
        return dict(jaw='open',span_mm=None)
    far,front = item['far_m'],item['front_m']
    span = distance(far,front)
    check(2.5 < span < 12.5 and item['wall_samples'] >= 24 and 8 <= item['rim_px'] <= 18
          and .10 < far[2] < .17 and .10 < front[2] < .16 and math.isfinite(item['edge_rad']))
    return dict(jaw='closed',span_mm=span,far_m=far,front_m=front,angle=item['edge_rad'])


@dataclass(frozen=True)
class Reading:
    stamp: float
    digest: str
    mm: float


class Gauge:
    """One parked reference and one time-ordered stream. Open frames invalidate the last scalar."""
    def __init__(self):
        self.stamp = -1.
        self.reference = None
        self.latest = None
        self.seen = set()
        self.stopped = False

    def observe(self,stamp,pixels,call):
        self.latest = None
        check(not self.stopped)
        self.stopped = True
        row = call['result']
        check(type(stamp) in (float,int) and math.isfinite(stamp) and stamp >= 0. and stamp>self.stamp
              and isinstance(pixels,str) and len(pixels)==64 and all(k in '0123456789abcdef' for k in pixels)
              and pixels not in self.seen and pixels == row['digest'] and row['bound'] is True
              and call['late'] is False and type(call['ms']) in (int,float) and 0 <= call['ms'] <= 200.)
        if row['jaw']=='open':
            check(self.reference is not None and row['span_mm'] is None)
        else:
            length = distance(row['far_m'],row['front_m'])
            angle,far = row['angle'],tuple(row['far_m'])
            check(row['jaw']=='closed' and math.isfinite(angle) and 2.5<length<12.5
                  and abs(length-row['span_mm'])<1.e-9)
            if self.reference is None:
                check(10.5<length<12.)
                self.reference = (length,angle,far)
            initial,edge,anchor = self.reference
            check(abs(angle-edge)<.01 and distance(anchor,far)<1.)
            self.latest = Reading(stamp,pixels,13.*(1.-length/initial))
        self.stamp = stamp
        self.seen.add(pixels)
        self.stopped = False
        return self.latest

    def conflict(self,stamp,pixels,wide_mm):
        """Veto only. A missing, mismatched or expired observation cannot support a comparison."""
        ref = self.latest
        return bool(self.stopped or ref is None or type(stamp) not in (int,float)
                    or ref.stamp != stamp or ref.digest != pixels or type(wide_mm) not in (int,float)
                    or not math.isfinite(wide_mm) or abs(ref.mm-wide_mm)>.80)


@contextmanager
def channel(offsets,fit,compact):
    shape = window.SHAPE if compact else window.FULL
    with patch.multiple(work,__file__=__file__,SHAPE=shape),work.channel(offsets,fit) as camera:
        yield camera


if __name__ == '__main__':
    # Resolve the registered buffer extent from the host's actual allocation at worker initialization.
    def buffers(block):
        shapes = [s for s in (window.FULL,window.SHAPE) if block.size == 8*math.prod(s)]
        check(len(shapes)==1)
        work.SHAPE = shapes[0]
        return original(block)

    original = work.buffers
    with patch.multiple(work,buffers=buffers,observe=lambda arrays,c:measure(arrays,c,work.SHAPE==window.SHAPE)):
        work.worker()
