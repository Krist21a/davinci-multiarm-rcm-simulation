"""Consume one verified shared camera page without retaining any view of its raw bytes."""
from hashlib import sha256

import numpy as np

import phase4_camera_local as local
import phase4_camera_packet as packet
from phase4_work_pipeline import readonly,suffix


def require(ok):
    if not ok:
        raise ValueError('invalid borrowed camera page')


class Borrowed(local.Buffer):
    """Only the synchronous capture owner may reissue a page after both fields were released."""
    active = None
    failed = False

    def request(self):
        require(self.active is None and not self.failed)
        return super().request()

    def receive(self):
        require(self.pending is not None and self.active is None and not self.failed)
        self.failed = True
        view = self.mapping.buf
        expected = (self.pending+self.key).encode('ascii')
        require(view[:64]==expected)
        split = 64+3*self.size
        fields = view[64:split].toreadonly(),view[split:64+7*self.size].toreadonly()
        self.active = fields,expected
        self.pending = None
        return fields

    def release(self,raw):
        require(self.active is not None)
        fields,header = self.active
        require(len(raw)==2 and all(a is b for a,b in zip(raw,fields,strict=True))
                and self.mapping.buf[:64]==header)
        for a in fields:
            a.release()
        self.active = None
        self.failed = False

    def close(self):
        self.failed = True
        if self.active is not None:
            for a in self.active[0]:
                a.release()
            self.active = None
        super().close()


def prefix(color,h,w):
    # Own the top-to-bottom output. No shared page survives this call.
    rgb = readonly(np.frombuffer(color,np.uint8).reshape(h,w,3)[::-1].copy())
    return rgb,sha256(memoryview(rgb).cast('B'))


def convert(pool,role,raw,draw):
    w,h,_ = packet.VIEWS[role]
    color,meters = raw
    require(all(type(v) is memoryview and v.readonly and v.c_contiguous and v.format=='B' for v in raw)
            and len(color)==3*w*h and len(meters)==4*w*h and h>1 and w>0)
    first = pool.submit(prefix,color,h,w)
    z = np.frombuffer(meters,'<f4').reshape(h,w)[::-1]
    # The noise draw belongs exclusively to this frame. Reuse it as the output depth allocation.
    depth = draw.standard_normal((h,w),dtype=np.float32)
    require(draw.used and depth.shape==(h,w) and depth.dtype==np.float32 and depth.flags.owndata
            and depth.flags.writeable and depth.flags.c_contiguous)
    np.multiply(depth,np.float32(packet.SIGMA),out=depth)
    np.add(z,depth,out=depth)
    valid = (z>0.) & (z<packet.FAR-1.e-6)
    valid &= (depth>0.) & (depth<packet.FAR)
    depth[~valid] = 0.
    depth,valid = readonly(depth),readonly(valid)
    # Comparisons exclude NaN and infinities, just as the explicit isfinite check does.
    return first,depth,valid,pool.submit(suffix,first,depth,valid)


def finish(role,converted):
    a,z,valid,pending = converted
    arrays = packet.packet(role,(a.result()[0],z,valid))
    rgb,digest = pending.result()
    require(rgb is arrays[0] and all(x.flags.owndata and not x.flags.writeable for x in arrays))
    return arrays,digest
