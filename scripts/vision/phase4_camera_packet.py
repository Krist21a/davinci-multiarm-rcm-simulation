"""Markerless ECM acquisition boundary. Only the noisy triplet leaves the host."""
import math
from time import perf_counter_ns

import numpy as np

VIEWS = dict(work=(1920, 1440, 36), review=(2560, 1920, 20))
FAR = .30
SIGMA = .0005
LIMIT_MS = 200.


class InvalidExposure(ValueError):
    pass


def check(ok):
    if not ok:
        raise InvalidExposure('invalid or stale camera exposure')


def sensor_arrays(role, color, meters, rng):
    """CoppeliaSim returns packed bottom-to-top rows. Noise is drawn top-to-bottom."""
    width, height, _ = VIEWS[role]
    n = width*height
    check(len(color) == 3*n and len(meters) == 4*n)
    rgb = np.frombuffer(color, np.uint8).reshape(height, width, 3)[::-1]
    z = np.frombuffer(meters, '<f4').reshape(height, width)[::-1]
    valid = np.isfinite(z) & (z > 0) & (z < FAR-1e-6)
    depth = z+rng.standard_normal(z.shape, dtype=np.float32)*SIGMA
    valid &= (depth > 0) & (depth < FAR)
    depth[~valid] = 0
    return rgb, depth, valid


def acquire(sim, camera, role, rng):
    """One exposure on a stationary, externally verified view. Restore the lens even on failure."""
    width, height, angle = VIEWS[role]
    key = sim.visionfloatparam_perspective_angle
    stamp = sim.getSimulationTime()
    old_size = list(sim.getVisionSensorRes(camera))
    old_angle = sim.getObjectFloatParam(camera, key)
    try:
        sim.setObjectFloatParam(camera, key, math.radians(angle))
        sim.setIntArray2Property(camera, 'resolution', [width, height])
        sim.handleVisionSensor(camera)
        rgb, size = sim.getVisionSensorImg(camera)
        z, z_size = sim.getVisionSensorDepth(camera, 1)
        check(list(size) == list(z_size) == [width, height]
              and abs(sim.getObjectFloatParam(camera, key)-math.radians(angle)) < 1.e-6)
        arrays = sensor_arrays(role, bytes(rgb), bytes(z), rng)
    finally:
        try:
            sim.setObjectFloatParam(camera, key, old_angle)
        finally:
            sim.setIntArray2Property(camera, 'resolution', old_size)
    check(stamp == sim.getSimulationTime() and list(sim.getVisionSensorRes(camera)) == old_size
          and abs(sim.getObjectFloatParam(camera, key)-old_angle) < 1.e-6)
    return stamp, arrays


def packet(role, arrays):
    """Normalize layout once, preserving the orientation and all sensor bits."""
    width, height, _ = VIEWS[role]
    check(type(arrays) is tuple and len(arrays) == 3 and all(type(a) is np.ndarray for a in arrays))
    rgb, depth, valid = arrays
    check(rgb.shape == (height, width, 3) and depth.shape == valid.shape == (height, width)
          and rgb.dtype == np.uint8 and depth.dtype == np.float32 and valid.dtype == bool)
    check(np.isfinite(depth).all() and depth.min() >= 0. and depth.max() <= FAR
          and np.array_equal(depth > 0., valid) and valid.any())
    return tuple(np.ascontiguousarray(x) for x in arrays)


class Session:
    """Latch both readers on time reversal, missing support, transport failure or a late reply."""
    def __init__(self, work, review):
        self.readers = dict(work=work, review=review)
        self.failed = True

    def reset(self):
        self.failed = True
        for reader in self.readers.values():
            reader.reset()
        self.stamp = -1.
        self.failed = False

    def read(self, role, stamp, arrays):
        start = perf_counter_ns()
        check(not self.failed)
        self.failed = True
        check(role in self.readers and type(stamp) in (float,int) and math.isfinite(stamp)
              and stamp >= 0 and stamp > self.stamp)
        call = self.readers[role].read(packet(role, arrays))
        ms = (perf_counter_ns()-start)*1e-6
        self.stamp = stamp
        late = ms > LIMIT_MS or call['late']
        self.failed = late or call['result']['bound'] is not True
        return dict(ms=ms, reader_ms=call['ms'], late=late, bound=not self.failed,
                    observation=None if self.failed else call['result'])

    def capture(self, sim, camera, role, rng):
        check(not self.failed)
        self.failed = True
        stamp, arrays = acquire(sim, camera, role, rng)
        self.failed = False
        return self.read(role, stamp, arrays)
