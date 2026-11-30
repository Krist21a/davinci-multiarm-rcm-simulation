"""Versioned 420179 jaw-only CAD raster model. Sensor input and projection K are unmodified."""
import ctypes
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess

import numpy as np

import stage1_errata_v1_2 as err
from stage1_errata_v1_2 import data, io

RUN = io.ROOT/'s1c_detector_v3_1'
STORE = Path(io.read(data.PROTOCOL_PATH)['splits_and_budget']['storage']['root'])/'_s1c_detector_v3_1'
DLL = STORE/'raster_v3_1.dll'
CPP = io.HERE/'raster_v3_1.cpp'
FACTOR = .5
UPSTREAM = ('https://raw.githubusercontent.com/CoppeliaRobotics/coppeliaSimLib/coppeliasim-v4.10.0-rev0/'
            'sourceCode/gui/rendering/shapeRendering.cpp')
UPSTREAM_SHA = '5bbe671d7d05dc35dd5a016caff497113ec38dd8bab67c34dcb1cc624595c3bc'


def build():
    if DLL.exists():
        raise FileExistsError(DLL)
    compiler = shutil.which('g++')
    if not compiler:
        raise RuntimeError('MinGW C++ compiler required')
    cmd = [compiler,'-O3','-std=c++17','-shared','-static-libstdc++','-static-libgcc',str(CPP),'-o',str(DLL)]
    subprocess.run(cmd,check=True)
    return dict(source_sha256=data.sha(CPP),dll_sha256=data.sha(DLL),command=cmd,
                compiler=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0])


@lru_cache(maxsize=1)
def kernel():
    native = io.read(RUN/'alignment_registration.json')['native']
    data.checked(CPP,native['source_sha256'])
    lib = ctypes.CDLL(str(data.checked(DLL,native['dll_sha256'])))
    fn = lib.draw_jaw
    arr = np.ctypeslib.ndpointer
    fn.argtypes = [arr(np.float64,ndim=2,flags='C_CONTIGUOUS'),arr(np.int32,ndim=2,flags='C_CONTIGUOUS'),
                   ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_double,arr(np.float64,ndim=2,flags='C_CONTIGUOUS')]
    fn.restype = None
    return fn


class Jaws:
    def __init__(self,cad):
        self.pin = cad['hinge_Y']
        self.meshes = []
        for s,key in ((1,'jaw_plus'),(-1,'jaw_minus')):
            v,f = cad[key+'_V'],np.ascontiguousarray(cad[key+'_F'],dtype=np.int32)
            if f.ndim!=2 or f.shape[1]!=3 or f.min()<0 or f.max()>=len(v):
                raise ValueError('invalid CAD mesh')
            self.meshes.append((s,v,f))

    def render(self,R,t,theta,k,*,offset=(0.,0.),factor=FACTOR,separate=False):
        union = np.full((data.SIZE,data.SIZE),np.inf)
        parts = []
        for side,v,f in self.meshes:
            a = side*theta/2
            sn,cs = np.sin(a),np.cos(a)
            rotation = R@np.array([[cs,-sn,0],[sn,cs,0],[0,0,1.]])
            xyz = v@rotation.T+(R@self.pin+t)
            q = np.divide(1.,xyz[:,2],out=np.zeros(len(v)),where=xyz[:,2]>1.e-5)
            uvz = np.column_stack((k[2:]+np.asarray(offset)-xyz[:,:2]*q[:,None]*k[:2],q))
            out = np.full_like(union,np.inf) if separate else union
            kernel()(uvz,f,len(f),out.shape[1],out.shape[0],factor,out)
            if separate:
                parts.append(out)
        return parts if separate else union
