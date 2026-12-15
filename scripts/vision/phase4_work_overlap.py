"""Restricted optical worker with an asynchronous digest and a synchronous result boundary."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_work_split as split
from phase4_work_split import work, packet, bridge, require


class Checked(work.Observer):
    def __init__(self, constants, pool):
        super().__init__(constants)
        self.pool = pool

    def read(self, inputs):
        require(all(not x.flags.writeable for x in inputs))
        future = self.pool.submit(bridge.optics.fingerprint,inputs)
        result = None
        try:
            if not self.failed:
                item = work.observe(inputs,self.constants)
                json.dumps(item,allow_nan=False)
                result = item
        except (ValueError,KeyError,TypeError,IndexError,ArithmeticError,np.linalg.LinAlgError):
            pass
        finally:
            fingerprint = future.result()
        if result is not None and fingerprint not in self.seen:
            self.seen.add(fingerprint)
            return dict(digest=fingerprint,bound=True,**result)
        self.failed = True
        return work.unknown(fingerprint)


def worker(role):
    with ThreadPoolExecutor(1) as pool:
        # Initialise the thread before the inherited process-wide audit hook is set.
        pool.submit(lambda: None).result()
        with patch.object(work,'Observer',lambda constants:Checked(constants,pool)):
            split.worker(role)


def dispatch(camera, inputs, orient):
    """Start the independent edge calculation while tip and sheet are still in flight."""
    require(not camera.failed)
    camera.failed = True
    start = perf_counter_ns()
    for device in camera.devices.values():
        device.reset()
    arrays = packet.packet('work',inputs)
    for dest,source in zip(camera.devices['edge'].buffer,arrays,strict=True):
        require(dest.shape == source.shape and source.flags.c_contiguous and dest.dtype == source.dtype)
        np.copyto(dest,source,casting='no')
    for device in camera.devices.values():
        bridge.write(device.proc.stdin,'capture')
    fingerprint = bridge.optics.fingerprint(arrays)
    parts = {}
    for name, device in camera.devices.items():
        remaining = (work.LIMIT_MS-(perf_counter_ns()-start)*1.e-6)/1000.
        reply = device.receive(max(0.,remaining))
        require(reply['digest'] == fingerprint)
        parts[name] = reply
        if name == 'edge':
            elapsed = (perf_counter_ns()-start)*1.e-6
            edge = split.call(reply if reply['bound'] is True else None,elapsed)
            if not edge['issue']:
                orient(edge['call'])
    camera.failed = False
    if all(p.get('bound') is True for p in parts.values()):
        _,blade = split.bind(fingerprint,parts)
    else:
        blade = None
    return fingerprint,edge,split.call(blade,(perf_counter_ns()-start)*1.e-6)


@contextmanager
def channel(offsets,fit):
    # Use the same memory owner, process isolation and cleanup as the preceding version.
    # Restore the launcher path as soon as the devices exist, before yielding the camera.
    from contextlib import ExitStack
    with ExitStack() as stack:
        with patch.object(split,'__file__',__file__):
            device = stack.enter_context(split.channel(offsets,fit))
        yield device


if __name__ == '__main__':
    worker(sys.argv[1])
