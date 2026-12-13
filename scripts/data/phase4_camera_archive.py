"""Lossless storage for future Phase 4 sensor triplets. No change to the camera."""
from hashlib import file_digest

import numpy as np


NATIVE = ('rgb', 'depth', 'valid')
PLANES = ('rgb', 'depth_le_bytes', 'valid')


def require(ok):
    if not ok:
        raise ValueError('invalid Phase 4 camera archive')


def validate(rgb, depth, valid):
    require(depth.ndim == 2 and min(depth.shape) > 0 and
            rgb.shape == (*depth.shape, 3) and valid.shape == depth.shape and
            rgb.dtype == np.uint8 and depth.dtype == '<f4' and valid.dtype == bool)
    require(np.isfinite(depth).all() and np.array_equal(valid, depth > 0)
            and not np.signbit(depth).any())


def write(stream, rgb, depth, valid):
    """Separate equal-significance bytes before DEFLATE. No arithmetic on depth."""
    validate(rgb, depth, valid)
    data = np.ascontiguousarray(depth).view('u1').reshape(*depth.shape, 4)
    planes = np.ascontiguousarray(np.moveaxis(data, -1, 0))
    np.savez_compressed(stream, rgb=rgb, depth_le_bytes=planes, valid=valid)


def decode(stream):
    with np.load(stream, allow_pickle=False) as z:
        require(tuple(z.files) == PLANES)
        planes = z['depth_le_bytes']
        require(planes.ndim == 3 and planes.shape[0] == 4 and planes.dtype == np.uint8)
        data = np.ascontiguousarray(np.moveaxis(planes, 0, -1))
        depth = data.view('<f4').reshape(planes.shape[1:])
        rgb, valid = (np.ascontiguousarray(z[k]) for k in ('rgb', 'valid'))
    validate(rgb, depth, valid)
    return rgb, depth, valid


def exposure(path, pin):
    with path.open('rb') as f:
        require(file_digest(f, 'sha256').hexdigest() == pin)
        f.seek(0)
        return decode(f)


class SensorArrays:
    """Scoped substitute for the camera module's NumPy binding during capture."""
    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def savez_compressed(stream, **arrays):
        if set(arrays).intersection(NATIVE):
            require(tuple(arrays) == NATIVE)
            write(stream, **arrays)
        else:
            # The same module records the separate, non-camera scoring sidecar.
            np.savez_compressed(stream, **arrays)
