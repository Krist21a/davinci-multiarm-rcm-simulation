"""Three isolated read-only views of the same WORK packet. No encoder or action inputs."""
from contextlib import ExitStack, contextmanager
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_camera_packet as packet
import phase4_entry_direction as direction
import phase4_lip_sampling as lip
from phase4_lip_sampling import bent, work, require

bridge = work.bridge
PARTS = ('edge','tip','surface')


def tip(inputs, constants, fixed):
    _,geometry,shape = fixed
    ref = bent.datum(*inputs,36)
    raw = bent.tip.estimate(*inputs,constants[0])
    require(raw.get('jaw') == 'closed' and 'front_m' in raw)
    refined = bent.arc.sensor.tool(inputs,ref,raw['tip_m'],geometry['profile'],shape)
    return dict(tip_m=refined['tip_m'], rough_m=raw['tip_m'], profile=refined)


def surface(inputs, fixed):
    cal,geometry,_ = fixed
    ref = bent.datum(*inputs,36)
    far,axes,half,error = bent.reference_frame(inputs,ref,geometry['rim'],geometry['bearing'])
    origin,shift = bent.fixed_rim(far,axes,cal['centres_m'])
    local,quality = lip.section(inputs,ref,origin,axes,half,geometry,cal)
    point = origin+.001*(np.asarray(local) @ axes)
    chart = dict(axes=axes.tolist(),far_m=origin.tolist(),half_mm=half,shift_mm=shift,
                 depth_check_mm=error,local_mm=local,**quality)
    return dict(point_m=point.tolist(), chart=chart)


def worker(role):
    require(role in PARTS)
    if role == 'edge':
        geometry = direction.surface.calibration()
        def observe(inputs, constants):
            return direction.direction(inputs,geometry)
    else:
        fixed = bent.calibration()
        def observe(inputs, constants):
            return tip(inputs,constants,fixed) if role == 'tip' else surface(inputs,fixed)
    # The original loop maps read-only arrays, installs the file/network restriction,
    # computes its own pixel digest and reports unknown on any unsupported measurement.
    with patch.object(bent.arc.sensor,'boundary',bent.arc.arc.boundary), patch.object(work,'observe',observe):
        work.worker()


@contextmanager
def process(block, calibration, role):
    with ThreadPoolExecutor(1) as pool:
        proc = subprocess.Popen([sys.executable,'-I','-B',str(Path(__file__).resolve()),role],
                                stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        try:
            camera = work.Camera(proc,block,pool)
            bridge.write(proc.stdin,dict(memory=block.name,calibration=calibration))
            require(camera.receive(15) == {'ready':True})
            yield camera
            if proc.poll() is None:
                bridge.write(proc.stdin,'stop')
                require(proc.wait(timeout=10) == 0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
            proc.stdin.close()
            proc.stdout.close()


def bind(pixel, parts):
    require(tuple(parts) == PARTS and all(v['digest'] == pixel and v['bound'] is True
                                          for v in parts.values()))
    tool, sheet = parts['tip'],parts['surface']
    blade = tool['tip_m']
    require(len(sheet['chart']['levels_px']) == 19 and tool['profile']['tip_m'] == blade)
    delta = np.asarray(sheet['point_m'])-np.asarray(blade)
    require(delta.shape == (3,) and np.isfinite(delta).all())
    mark = dict(prefix=0,point_m=sheet['point_m'],displacement_m=delta.tolist(),cross_checked=False)
    obs = dict(digest=pixel,bound=True,jaw='closed',mode='measured',uncut_hypothesis=True,
               landmark=mark,chart=dict(sheet['chart'],tip_m=blade),
               tip_m=blade,rough_m=tool['rough_m'],profile=tool['profile'])
    return parts['edge'],obs


def call(observation, ms):
    if ms > work.LIMIT_MS:
        return dict(issue='late',ms=ms)
    if observation is None:
        return dict(issue='refused',ms=ms)
    result = dict(observation=observation,reader_ms=ms,ms=ms,bound=True,late=False,agreement=False)
    return dict(issue=None,ms=ms,call=result)


class Split:
    def __init__(self, devices):
        self.devices = devices
        self.failed = False

    def read(self, inputs):
        # Never reuse this packet buffer while a reader still owns the preceding exposure.
        require(not self.failed)
        self.failed = True
        start = perf_counter_ns()
        for camera in self.devices.values():
            camera.reset()
        arrays = packet.packet('work',inputs)
        buffers = self.devices['edge'].buffer
        for dest,source in zip(buffers,arrays,strict=True):
            require(dest.shape == source.shape and source.flags.c_contiguous and dest.dtype == source.dtype)
            np.copyto(dest,source,casting='no')
        for camera in self.devices.values():
            bridge.write(camera.proc.stdin,'capture')
        fingerprint = bridge.optics.fingerprint(arrays)
        parts, elapsed = {}, {}
        for name, camera in self.devices.items():
            remaining = (work.LIMIT_MS - (perf_counter_ns()-start)*1.e-6)/1000.
            reply = camera.receive(max(0.,remaining))
            require(reply['digest'] == fingerprint)
            parts[name] = reply
            elapsed[name] = (perf_counter_ns()-start)*1.e-6
        self.failed = False
        if all(p.get('bound') is True for p in parts.values()):
            edge,blade = bind(fingerprint, parts)
        else:
            edge = blade = None
        return (fingerprint,call(edge,elapsed['edge']),call(blade,(perf_counter_ns()-start)*1.e-6))


@contextmanager
def channel(offsets, fit):
    calibration = work.calibration([offsets,fit])
    block = shared_memory.SharedMemory(create=True,size=8*work.SHAPE[0]*work.SHAPE[1])
    try:
        with ExitStack() as stack:
            devices = {part:stack.enter_context(process(block,calibration,part)) for part in PARTS}
            yield Split(devices)
    finally:
        block.close()
        block.unlink()


if __name__ == '__main__':
    worker(sys.argv[1])
