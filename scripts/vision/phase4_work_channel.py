"""Isolated, camera-local WORK observations. No motion, sequence or REVIEW input."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from multiprocessing import shared_memory
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase4_narrow_channel as bridge
import phase4_work_chart_v3 as chart

SHAPE = (1440, 1920)
CALIBRATION = 'b9d8dccaf945bec2c8e9be3bd631dc0fd0f99bcc8ec35ddff238bb447c85490d'
LIMIT_MS = 200.


def check(value):
    if not value:
        raise ValueError('invalid WORK packet')


def calibration(data):
    raw = json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    check(sha256(raw).hexdigest() == CALIBRATION)
    return json.loads(raw)


def buffers(block):
    rgb = np.ndarray((*SHAPE, 3), np.uint8, buffer=block.buf)
    depth = np.ndarray(SHAPE, '<f4', buffer=block.buf, offset=rgb.nbytes)
    valid = np.ndarray(SHAPE, bool, buffer=block.buf, offset=rgb.nbytes+depth.nbytes)
    return rgb, depth, valid


def unknown(digest):
    return dict(digest=digest, bound=False, jaw=None, tip_m=None, front_m=None,
                chart=None, landmark=None)


def observe(inputs, constants):
    """Keep blade-derived TCP separate from the bias-corrected chart origin."""
    offsets, fit = constants
    item = chart.prior.tip.estimate(*inputs, offsets)
    jaw = item.get('jaw')
    check(jaw in ('closed', 'open') and 'tip_m' in item)
    front = frame = mark = None
    if jaw == 'closed':
        front = item['front_m']
        candidate = chart.calibrated(*inputs, offsets, fit)
        if candidate['observed']:
            # A short remaining span can still show the tool without a next target.
            mark = chart.landmark(candidate)
            if mark is not None:
                frame = candidate
    return dict(jaw=jaw, tip_m=item['tip_m'], front_m=front, chart=frame, landmark=mark)


class Observer:
    def __init__(self, constants):
        self.constants = calibration(constants)
        self.reset()

    def reset(self):
        self.failed = False
        self.seen = set()

    def read(self, inputs):
        digest = bridge.optics.fingerprint(inputs)
        if not self.failed and digest not in self.seen:
            self.seen.add(digest)
            try:
                item = observe(inputs, self.constants)
                json.dumps(item, allow_nan=False)
                return dict(digest=digest, bound=True, **item)
            except (ValueError, KeyError, TypeError, IndexError, ArithmeticError, np.linalg.LinAlgError):
                pass
        self.failed = True
        return unknown(digest)


def worker():
    init = bridge.receive(sys.stdin)
    check(set(init) == {'memory', 'calibration'})
    obs = Observer(init['calibration'])
    block = shared_memory.SharedMemory(name=init['memory'])
    try:
        inputs = buffers(block)
        for array in inputs:
            array.flags.writeable = False
        # Trigger lazy numeric imports before restricting file access.
        np.polyfit(np.arange(4.), np.arange(4.), 1)
        np.median(np.arange(5.))
        np.linalg.lstsq(np.eye(3), np.ones(3), rcond=None)
        sys.addaudithook(bridge.restricted)
        bridge.write(sys.stdout, {'ready': True})
        while True:
            op = bridge.receive(sys.stdin)
            if op == 'stop':
                return
            if op == 'reset':
                obs.reset()
                bridge.write(sys.stdout, {'reset': True})
            else:
                check(op == 'capture')
                bridge.write(sys.stdout, obs.read(inputs))
    finally:
        block.close()


class Camera:
    def __init__(self, proc, block, pool):
        self.proc = proc
        self.buffer = buffers(block)
        self.pool = pool
        self.fault = True

    def receive(self, timeout):
        try:
            return self.pool.submit(bridge.receive, self.proc.stdout).result(timeout=timeout)
        except TimeoutError:
            # Never let a delayed pipe reply become the next exposure.
            self.proc.kill()
            raise

    def reset(self):
        self.fault = True
        bridge.write(self.proc.stdin, 'reset')
        check(self.receive(10) == {'reset': True})
        self.fault = False

    def read(self, inputs):
        start = perf_counter_ns()
        digest = None
        result = unknown(None)
        previous = self.fault
        self.fault = True
        try:
            check(not previous and type(inputs) in (tuple, list) and len(inputs) == 3)
            for dest, source in zip(self.buffer, inputs, strict=True):
                check(type(source) is np.ndarray and source.shape == dest.shape
                      and source.dtype == dest.dtype and source.flags.c_contiguous)
                np.copyto(dest, source, casting='no')
            bridge.write(self.proc.stdin, 'capture')
            digest = bridge.optics.fingerprint(inputs)
            remaining = (LIMIT_MS - (perf_counter_ns()-start)*1e-6)/1000
            reply = self.receive(max(0., remaining))
            check(reply['digest'] == digest and reply['bound'] is True)
            result = reply
        except (ValueError, TypeError, KeyError, OSError, EOFError, TimeoutError):
            pass
        ms = (perf_counter_ns()-start)*1e-6
        self.fault = not result['bound'] or ms > LIMIT_MS
        return dict(result=unknown(digest) if self.fault else result, ms=ms, late=ms > LIMIT_MS)


@contextmanager
def channel(offsets, fit):
    constants = calibration([offsets, fit])
    block = shared_memory.SharedMemory(create=True, size=8*SHAPE[0]*SHAPE[1])
    proc = None
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            proc = subprocess.Popen([sys.executable, '-I', '-B', str(Path(__file__).resolve())],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            try:
                cam = Camera(proc, block, pool)
                bridge.write(proc.stdin, dict(memory=block.name, calibration=constants))
                check(cam.receive(15) == {'ready': True})
                yield cam
                if proc.poll() is None:
                    bridge.write(proc.stdin, 'stop')
                    check(proc.wait(timeout=10) == 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=10)
                proc.stdin.close()
                proc.stdout.close()
    finally:
        block.close()
        block.unlink()


if __name__ == '__main__':
    worker()
