"""Route local border depths to the unmodified closed WORK sequence in a single camera call."""
from contextlib import contextmanager
from time import perf_counter_ns

import numpy as np

import phase4_span_plane as depth
import run_phase4_role_wall as wall

check = wall.check


def replace_borders(control,span):
    """Every fitted point must belong to exactly the original sensor ray."""
    check(control['observed'] is True and control['bound'] is True and control['jaw']=='closed'
          and control.get('state') in (None,'near','remote') and span is not None,'unverified optical support')
    digest = control.get('digest')
    check(isinstance(digest,str) and len(digest)==64 and all(c in '0123456789abcdef' for c in digest),
          'missing image binding')
    old = np.asarray(control['borders'],float)
    new = np.asarray(span['borders'],float)
    check(old.shape==new.shape==(2,6,3) and np.isfinite([old,new]).all()
          and np.all((.10<new[:,:,2])&(new[:,:,2]<.17)) and np.all((.10<old[:,:,2])&(old[:,:,2]<.17))
          and np.allclose(old/old[:,:,2,None],new/new[:,:,2,None],atol=1.e-12,rtol=0.),
          'shifted or invalid ray')
    quality = span['quality']
    check(len(quality)==12,'missing border')
    for q,dz in zip(quality,((new-old)[:,:,2]*1000.).ravel(),strict=True):
        check(type(q['n']) is int and 72<=q['n']<=112 and 0.<=q['scatter_mm']<1.5
              and abs(dz)<=.35 and abs(dz-q['change_mm'])<1.e-9,'changed depth evidence')
    return dict(control,borders=new.tolist())


class Reader:
    def __init__(self,camera):
        self.camera = camera
        self.failed = True

    def reset(self):
        self.failed = True
        self.camera.reset()
        self.failed = False

    def read(self,arrays):
        start = perf_counter_ns()
        check(not self.failed,'stopped border reader')
        self.failed = True
        packet = self.camera.read(arrays)
        row = packet['result']
        result = depth.work.unknown(row.get('digest'))
        try:
            control = wall.route(row)
            result = replace_borders(control,row['span'])
        except (ValueError,KeyError,IndexError,TypeError,ArithmeticError):
            pass
        elapsed = (perf_counter_ns()-start)*1.e-6
        timing = packet.get('ms')
        late = (packet.get('late') is not False or type(timing) not in (float,int)
                or not 0.<=timing<=elapsed<=200.)
        self.failed = late or not result['bound']
        if self.failed:
            result = depth.work.unknown(row.get('digest'))
        return dict(result=result,ms=elapsed,late=late)


@contextmanager
def channel(constants):
    with depth.channel(constants) as camera:
        yield Reader(camera)
