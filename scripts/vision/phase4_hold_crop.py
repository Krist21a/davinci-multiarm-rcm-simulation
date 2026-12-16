"""Exact native centre crop. Only the unchanged, read-only entrance may be reused."""
from hashlib import sha256

import numpy as np


def require(ok):
    if not ok:
        raise ValueError('invalid native HOLD crop')


def digest(arrays):
    h = sha256()
    for a in arrays:
        h.update(memoryview(a).cast('B'))
    return h.hexdigest()


def crop(rgb,z):
    require(rgb.shape==(960,1280,3) and z.shape==(960,1280)
            and rgb.dtype==np.uint8 and z.dtype==np.float32
            and np.isfinite(z).all() and z.min()>=0. and z.max()<.30)
    fields = []
    for a in (rgb,z):
        raw = np.ascontiguousarray(a[224:736,384:896])
        # The immutable bytes own their lifetime even when the next shutter replaces the buffer.
        fields.append(np.frombuffer(raw.tobytes(),a.dtype).reshape(raw.shape))
    return tuple(fields)


class Session:
    def __init__(self,roles,lens):
        require(tuple(roles)==('reference','arrival','confirm','near','verify','adjusted','settled','park')
                and lens.far==.30 and lens.lut.dtype==np.uint8 and lens.lut.shape==(256,3)
                and (lens.lut==np.arange(256)[:,None]).all())
        self.roles = tuple(roles)
        self.position = 0
        self.origin = None
        self.last = -1.
        self.seen = set()
        self.failed = False

    def _prepare(self,tag,stamp,arrays):
        require(not self.failed)
        self.failed = True
        require(self.position<len(self.roles) and self.roles[self.position]==tag
                and np.isfinite(stamp) and stamp>=0 and stamp>self.last and len(arrays)==3)
        rgb,z,valid = arrays
        require(all(a.flags.c_contiguous and not a.flags.writeable for a in arrays)
                and valid.dtype==bool and np.array_equal(z>0.,valid) and valid.any())
        source = digest(arrays)
        pixels = crop(rgb,z)
        token = digest(pixels)
        require(token not in self.seen)
        self.seen.add(token)
        meta = dict(source=source,digest=token,stamp=stamp)
        pair = [(pixels,meta)]
        if self.position==1:
            self.origin = pixels,meta.copy()
        elif self.position>1:
            first,binding = self.origin
            require(all(not a.flags.writeable for a in first) and digest(first)==binding['digest'])
            pair.insert(0,(first,binding.copy()))
        self.position += 1
        self.last = stamp
        return pair

    def measure(self,tag,meta,arrays,ask,focus,stage):
        pairs = self._prepare(tag,meta['stamp'],arrays)
        packets,ids = zip(*pairs)
        single = len(pairs)==1
        reply = ask(focus,packets*2 if single else packets)
        require((reply['current'] is None)==single)
        if single:
            reply['staging'] = stage(reply['facts'],meta)
        result = dict(reply,ids=list(ids))
        self.failed = False
        return result
