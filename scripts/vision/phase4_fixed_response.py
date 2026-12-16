"""Exact application of one preregistered RGB lookup table to a native HOLD crop."""
import numpy as np

from phase4_hold_crop import crop,digest


# Use the same channel-independent quantization as the full optical replay.
TABLE = np.rint(.6*np.arange(256)).astype(np.uint8).tobytes()
ORDER = ('reference','arrival','confirm','near','verify','adjusted','settled','park')


def require(ok):
    if not ok:
        raise ValueError('invalid fixed-response observation')


def verify(lens):
    require(lens.far==.30 and lens.lut.dtype==np.uint8 and lens.lut.shape==(256,3)
            and all(lens.lut[:,k].tobytes()==TABLE for k in range(3)))


def mapped(rgb):
    require(rgb.dtype==np.uint8 and rgb.shape in ((512,512,3),(960,1280,3)))
    return np.frombuffer(rgb.tobytes().translate(TABLE),np.uint8).reshape(rgb.shape)


class Session:
    """Bind the raw three-channel sensor packet and the processed worker input separately."""
    def __init__(self,lens):
        verify(lens)
        self.position = 0
        self.origin = None
        self.last = -1.
        self.seen = set()
        self.failed = False

    def measure(self,tag,meta,arrays,ask,focus,stage):
        require(not self.failed)
        self.failed = True
        stamp = meta['stamp']
        require(self.position<len(ORDER) and tag==ORDER[self.position] and np.isfinite(stamp)
                and stamp>=0. and stamp>self.last and len(arrays)==3)
        rgb,z,valid = arrays
        require(all(a.flags.c_contiguous and not a.flags.writeable for a in arrays)
                and valid.dtype==bool and valid.any() and np.array_equal(z>0.,valid))
        source = digest(arrays)
        color,depth = crop(rgb,z)
        current = mapped(color),depth
        token = digest(current)
        require(token not in self.seen)
        row = dict(stamp=stamp,source=source,digest=token)
        single = self.position<2
        if single:
            packets,ids = (current,current),[row]
        else:
            first,proof = self.origin
            require(all(not a.flags.writeable for a in first) and digest(first)==proof['digest'])
            packets,ids = (first,current),[proof.copy(),row]
        reply = ask(focus,packets)
        require((reply['current'] is None)==single)
        if single:
            reply['staging'] = stage(reply['facts'],meta)
        if tag=='arrival':
            self.origin = current,row.copy()
        result = dict(reply,ids=ids)
        self.seen.add(token)
        self.position += 1
        self.last = stamp
        self.failed = False
        return result
