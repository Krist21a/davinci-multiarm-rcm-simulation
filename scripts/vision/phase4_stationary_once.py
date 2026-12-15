"""Share identical optical computations only during a single read-only WORK call."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_arc_channel as original
import phase4_blade_profile as blade
import phase4_closed_profile as profile
import phase4_closed_surface as closed
import phase4_open_distance as distance
import phase4_open_distance_v2 as mount
import phase4_open_flanks as flanks
import phase4_optical_tip as tip
import phase4_optical_tip_v2 as detector
import phase4_rim_profile as rim
import phase4_work_chart_v2 as chart

work = original.work
DATUM = (blade,profile,closed,distance,mount,flanks,tip,detector,rim,chart)


def local(inputs,fn,*,immutable=False):
    """Call-local object identity, never a digest or a buffer address across shutters."""
    result = None
    parameter = None
    ready = False

    def once(rgb,depth,valid,arg):
        nonlocal result,parameter,ready
        work.check(rgb is inputs[0] and depth is inputs[1] and valid is inputs[2])
        if not ready:
            result = fn(rgb,depth,valid,arg)
            parameter = arg
            ready = True
        work.check(parameter is arg)
        return result if immutable else deepcopy(result)

    return once


def observe(reader,inputs,constants):
    work.check(len(inputs)==3 and all(not a.flags.writeable for a in inputs))
    # The isolated worker serves exactly one capture at a time. Aliases are
    # restored even on a refusal, before the next memory block may be read.
    with ExitStack() as stack:
        def share(modules,name,frozen=False):
            fn = getattr(modules[0],name)
            work.check(all(getattr(m,name) is fn for m in modules))
            cached = local(inputs,fn,immutable=frozen)
            for module in modules:
                stack.enter_context(patch.object(module,name,cached))

        share(DATUM,'datum',True)
        share((detector,),'estimate')
        share((rim,),'thickness')
        share((distance,closed),'edge')
        share((profile,),'sections')
        return reader(inputs,constants)


@contextmanager
def channel(offsets,fit):
    with patch.object(work,'__file__',__file__),work.channel(offsets,fit) as reader:
        yield reader


if __name__=='__main__':
    with original.install():
        reader = work.observe
        with patch.object(work,'observe',lambda inputs,constants:observe(reader,inputs,constants)):
            work.worker()
