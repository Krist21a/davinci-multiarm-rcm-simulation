"""Native correspondence/seed kernels with frozen fallback for the v3.3 optical pose reader."""
import ctypes
from contextlib import contextmanager
import hashlib
from pathlib import Path
import threading
import time
import weakref

import numpy as np

DLL = Path('F:/davinci_m5_learn/s2c_pose_kernels_v3_3.dll')
DLL_SHA256 = '9d0bc3a2f6bfe014e5b5f77b69bbad49172605385af08aa1348d0a351a1accd0'
FACTOR = .5
MAX_FEATURES = 36


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def _load_dll():
    if not DLL.is_absolute() or sha256(DLL)!=DLL_SHA256:
        raise RuntimeError('pose kernel DLL SHA-256 mismatch')
    lib = ctypes.CDLL(str(DLL))
    arr = np.ctypeslib.ndpointer
    fp = arr(np.float64,flags='C_CONTIGUOUS')
    ii = arr(np.int32,flags='C_CONTIGUOUS')
    hits_fn = lib.hits_roi_c
    hits_fn.argtypes = [fp,fp,ii,ctypes.c_int,ii,ii,ctypes.c_int,ctypes.c_int,ctypes.c_double,fp,fp,fp,fp]
    hits_fn.restype = None
    refine_fn = lib.refine_seed_c
    refine_fn.argtypes = [fp,fp,ctypes.c_int,fp,fp,fp,fp,fp]
    refine_fn.restype = ctypes.c_int
    return lib,hits_fn,refine_fn


LIB,_native_hits,_native_refine = _load_dll()
_tls = threading.local()


def _stats():
    return getattr(_tls,'kernel_stats',None)


def _record(kind,native_ms,total_ms):
    stats = _stats()
    if stats is not None:
        stats[kind+'_calls'] += 1
        stats[kind+'_ms'] += native_ms
        stats[kind+'_total_ms'] += total_ms


@contextmanager
def kernel_scope(stats):
    previous = _stats()
    _tls.kernel_stats = stats
    try:
        yield stats
    finally:
        _tls.kernel_stats = previous


def kernel_stats():
    return dict(hits_calls=0,refine_calls=0,hits_ms=0.,refine_ms=0.,hits_total_ms=0.,refine_total_ms=0.,refine_fallback_calls=0)


def _float_array(name,value,shape):
    arr = np.asarray(value)
    if arr.shape!=shape or not np.issubdtype(arr.dtype,np.number) or np.issubdtype(arr.dtype,np.complexfloating):
        raise ValueError(name+' shape/type')
    arr = np.ascontiguousarray(arr,dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(name+' finite')
    return arr


_mesh_cache = weakref.WeakKeyDictionary()
_mesh_lock = threading.Lock()


def _validate_mesh(mesh):
    with _mesh_lock:
        try:
            return _mesh_cache[mesh]
        except (KeyError,TypeError):
            pass
    pin = _float_array('mesh pin',getattr(mesh,'pin',None),(3,))
    meshes = getattr(mesh,'meshes',None)
    if type(meshes) not in (list,tuple) or not meshes:
        raise ValueError('mesh list')
    out = []
    for item in meshes:
        if type(item) not in (list,tuple) or len(item)!=3:
            raise ValueError('mesh entry')
        side,vertices,faces = item
        if side not in (-1,1):
            raise ValueError('mesh side')
        vv = np.asarray(vertices)
        ff = np.asarray(faces)
        if vv.ndim!=2 or vv.shape[1]!=3 or not len(vv):
            raise ValueError('mesh vertices shape')
        if not np.issubdtype(vv.dtype,np.number) or np.issubdtype(vv.dtype,np.complexfloating) or not np.isfinite(vv).all():
            raise ValueError('mesh vertices finite')
        if ff.ndim!=2 or ff.shape[1]!=3 or not np.issubdtype(ff.dtype,np.integer):
            raise ValueError('mesh faces shape/type')
        if ff.size and (int(ff.min())<0 or int(ff.max())>=len(vv) or int(ff.max())>np.iinfo(np.int32).max):
            raise ValueError('mesh face index')
        # Do not cache caller-owned index buffers after validating their bounds.
        out.append((int(side),np.array(vv,dtype=np.float64,order='C',copy=True),np.array(ff,dtype=np.int32,order='C',copy=True)))
    validated = pin,out
    with _mesh_lock:
        try:
            _mesh_cache[mesh] = validated
        except TypeError:
            pass
    return validated


def hits(mesh,A,b,jaw,k,rz,z,use):
    total_start = time.perf_counter_ns()
    native_ns = 0
    try:
        A = _float_array('rotation',A,(3,3))
        b = _float_array('translation',b,(3,))
        k = _float_array('intrinsics',k,(4,))
        if isinstance(jaw,(bool,np.bool_)) or not np.isscalar(jaw) or not np.isfinite(jaw):
            raise ValueError('jaw finite')
        jaw = float(jaw)
        rz = np.asarray(rz);z = np.asarray(z);use = np.asarray(use)
        if rz.ndim!=2 or z.shape!=rz.shape or use.shape!=rz.shape or use.dtype!=np.bool_:
            raise ValueError('hit image shape/type')
        if (not np.issubdtype(rz.dtype,np.number) or not np.issubdtype(z.dtype,np.number) or
                np.issubdtype(rz.dtype,np.complexfloating) or np.issubdtype(z.dtype,np.complexfloating)):
            raise ValueError('hit image numeric')
        pin,meshes = _validate_mesh(mesh)
        ids = np.flatnonzero(use&np.isfinite(rz))
        if len(ids)<10:
            return None
        ids = ids[np.linspace(0,len(ids)-1,min(64,len(ids)),dtype=int)]
        y,x = [np.ascontiguousarray(v,dtype=np.int32) for v in np.unravel_index(ids,rz.shape)]
        n = len(x)
        local = np.zeros((n,3));best = np.full(n,np.inf);side = np.zeros(n);geom = np.zeros(n)
        for s,v,f in meshes:
            sn,cs = np.sin(s*jaw/2),np.cos(s*jaw/2)
            rot = A@np.array([[cs,-sn,0.],[sn,cs,0.],[0.,0.,1.]])
            xyz = v@rot.T+(A@pin+b)
            q = np.divide(1.,xyz[:,2],out=np.zeros(len(v)),where=xyz[:,2]>1e-5)
            uv = k[2:]-xyz[:,:2]*q[:,None]*k[:2]
            uvq = np.ascontiguousarray(np.column_stack((uv,q)),dtype=np.float64)
            start = time.perf_counter_ns()
            _native_hits(uvq,v,f,len(f),x,y,n,s,FACTOR,best,side,geom,local)
            native_ns += time.perf_counter_ns()-start
        if not np.allclose(best,np.asarray(rz)[y,x],rtol=0,atol=1e-9):
            return None
        return local,side,z[y,x].astype(float)-(best-geom)
    finally:
        _record('hits',native_ns/1e6,(time.perf_counter_ns()-total_start)/1e6)


def refine_seed(local,image,k,R,t):
    total_start = time.perf_counter_ns()
    native_ns = 0
    try:
        raw = np.asarray(local)
        if raw.ndim!=2 or raw.shape[1]!=3 or not 4<=len(raw)<=MAX_FEATURES:
            raise ValueError('refine local shape')
        local = _float_array('refine local',local,(len(raw),3))
        image = _float_array('refine image',image,(len(raw),2))
        k = _float_array('intrinsics',k,(4,))
        R = _float_array('rotation',R,(3,3))
        t = _float_array('translation',t,(3,))
        A = np.zeros((3,3));b = np.zeros(3)
        start = time.perf_counter_ns()
        status = _native_refine(local,image,len(local),k,R,t,A,b)
        native_ns = time.perf_counter_ns()-start
        if status==0:
            stats=_stats()
            if stats is not None: stats['refine_fallback_calls']+=1
            from s2u3a1_fast_pose_reader import refine_seed as frozen_seed
            return frozen_seed(local,image,k,R,t)
        if status!=1:
            return None
        return A.copy(),b.copy()
    finally:
        _record('refine',native_ns/1e6,(time.perf_counter_ns()-total_start)/1e6)


def _reader_dependencies():
    import s2c_fast_pose_reader_v2 as fast_v2
    import s2u3a1_fast_pose_reader as fast
    import s2u3a_detector_world_b as frozen_detector
    return fast_v2,fast,frozen_detector


class Reader:
    def __init__(self,*args,**kwargs):
        raise RuntimeError('bind_reader() is required after optical shims and kernel binding')


def bind_reader():
    global Reader
    if Reader.__module__==__name__ and Reader.__name__=='BoundReader':
        return Reader
    fast_v2,fast,frozen_detector = _reader_dependencies()
    class BoundReader(fast_v2.Reader):
        _estimate = frozen_detector.bind(fast.Reader._estimate,hits=hits,refine_seed=refine_seed)
    BoundReader.__module__ = __name__
    Reader = BoundReader
    return Reader
