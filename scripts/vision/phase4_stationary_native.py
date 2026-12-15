"""Single-pass host preprocessing of a pair of noisy camera packets."""
import ctypes as ct
from hashlib import sha256
import math

import numpy as np

from phase4_stationary_far import CHANGE, FAR, Incompatible, packets

PIN = '19189c6133455f82ca5843027c51c13039755fc9feb303fa88833a49c8bb5374'


def kernel(path):
    """Only load the registered local binary. Its source is checked by the replay."""
    path = path.resolve(strict=True)
    if sha256(path.read_bytes()).hexdigest()!=PIN:
        raise ValueError('unregistered pixel kernel')
    function = ct.CDLL(str(path)).stationary_merge
    array = np.ctypeslib.ndpointer
    src = array(dtype=np.float32,ndim=2,flags=('C_CONTIGUOUS','ALIGNED'))
    dest = array(dtype=np.float32,ndim=2,flags=('C_CONTIGUOUS','ALIGNED','WRITEABLE'))
    mask = array(dtype=np.bool_,ndim=2,flags=('C_CONTIGUOUS','ALIGNED','WRITEABLE'))
    function.argtypes = [ct.c_size_t,src,src,ct.c_float,ct.c_float,dest,mask,
                         ct.POINTER(ct.c_uint32),ct.POINTER(ct.c_float)]
    function.restype = ct.c_int
    return function


def combine(first,second,*,merge):
    rgb,a,valid = packets.packet('work',first)
    other,b,mask = packets.packet('work',second)
    if not np.array_equal(rgb,other):
        raise Incompatible('color')
    packets.check(a.shape==b.shape and valid.shape==mask.shape==a.shape and a.size<=1920*1440)
    depth,retain = np.empty_like(a),np.empty_like(valid)
    counts,nearest = (ct.c_uint32*2)(),ct.c_float()
    code = merge(a.size,a,b,FAR,CHANGE,depth,retain,counts,ct.byref(nearest))
    if code in (1,2):
        raise Incompatible('validity' if code==1 else 'depth')
    packets.check(code==0)
    sample = retain[::8,::8]
    if sample.sum()<4096:
        raise Incompatible('support')
    dz = (a[::8,::8][sample].astype(float)-b[::8,::8][sample])*1000.
    mean,rms = float(np.mean(dz)),float(np.sqrt(np.mean(dz*dz)))
    nominal = math.sqrt(2.)*1000.*packets.SIGMA
    if abs(mean)>.02 or not .90*nominal<=rms<=1.10*nominal:
        raise Incompatible('depth')
    return (rgb,depth,retain),dict(samples=len(dz),mean_mm=mean,rms_mm=rms,
        removed=counts[0],discrepant=counts[1],nearest_m=nearest.value if counts[1] else None)
