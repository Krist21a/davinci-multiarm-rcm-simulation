"""Image-only WORK measurements and one-use cross-view agreement. No controls."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_camera_packet as packet
import phase4_closed_sections as closed
import phase4_projected_channel as review

work = closed.original.work
sensor = closed.original.sensor
BASE = closed.original.previous.BASE


def observe(inputs,constants,fixed):
    base = BASE(inputs,constants)
    if base['jaw']=='open':
        reading = sensor.wall.observe(*inputs,constants[0],fixed['rim'])
        work.check(reading['observed'] and reading['rough_m']==base['tip_m']
                   and all(base[k] is None for k in ('chart','landmark','front_m')))
        return dict(base,tip_m=reading['tip_m'],distance=reading,mode='open')
    work.check(base['jaw']=='closed' and base['front_m'] is not None)
    if base['landmark'] is None:
        # After a bite or at the endpoint, retain only the coarse tool and front.
        work.check(base['chart'] is None)
        return dict(base,mode='tracking')
    with patch.object(sensor,'tool',closed.tool):
        return dict(sensor.observe(inputs,base,fixed),mode='measured')


@contextmanager
def channel(offsets,fit):
    with patch.object(work,'__file__',__file__),work.channel(offsets,fit) as reader:
        yield reader


class Sequence:
    """Check agreement across shutters without caching a target or issuing a command."""
    def __init__(self,work_reader,review_reader):
        self.session = packet.Session(work_reader,review_reader)
        self.stopped = True

    def reset(self):
        self.stopped = True
        self.session.reset()
        self.parked = self.reviewed = None
        self.previous = None
        self.seen = set()
        self.stopped = False

    def read(self,role,stamp,arrays):
        packet.check(not self.stopped)
        self.stopped = True
        call = self.session.read(role,stamp,arrays)
        call['agreement'] = False
        if not call['bound']:
            return call
        obs = call['observation']
        digest = obs['digest']
        packet.check(digest not in self.seen)
        self.seen.add(digest)
        if role=='review':
            prefix = obs['prefix']
            packet.check(type(prefix) is int and obs['head']=='unknown' and obs['candidate'] is False
                         and obs['wall']==('UNCUT' if prefix==0 else 'FULL')
                         and obs['decision']==('UNCUT' if prefix==0 else 'UNKNOWN'))
            if prefix==9:
                packet.check(self.previous=='tracking' and self.parked is None and self.reviewed is None)
                return call
            packet.check(self.previous=='measured' and prefix==self.parked and self.reviewed is None)
            self.reviewed = prefix
            self.previous = 'review'
        else:
            mode,mark = obs['mode'],obs['landmark']
            if mode=='measured':
                packet.check(obs['jaw']=='closed' and mark is not None and not mark['cross_checked'])
                prefix = mark['prefix']
                packet.check(type(prefix) is int and prefix in (0,3,5,7))
                if self.previous=='review':
                    packet.check(self.reviewed==prefix==self.parked)
                    call['agreement'] = True
                    self.parked = self.reviewed = None
                else:
                    packet.check(self.previous in (None,'tracking') and self.parked is None)
                    self.parked = prefix
            else:
                packet.check(mark is None and obs['chart'] is None and self.parked is None and self.reviewed is None)
                if mode=='open':
                    packet.check(obs['jaw']=='open' and self.previous=='measured')
                else:
                    packet.check(mode=='tracking' and obs['jaw']=='closed' and self.previous in ('open','tracking'))
            self.previous = mode
        self.stopped = False
        return call


if __name__=='__main__':
    fixed = closed.original.calibration()
    with patch.object(work,'observe',lambda inputs,constants:observe(inputs,constants,fixed)):
        work.worker()
