"""Cal-only refinement: full silhouette for escaped hypotheses, without restarting the entire fit."""
import ctypes
from functools import lru_cache
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.optimize._lsq.common import make_strictly_feasible
from scipy.optimize._lsq.least_squares import construct_loss_function
from scipy.optimize._lsq.trf import trf_bounds
import torch

import s2u3a1_protocol as cfg
import s2u3a1_pose_eval as baseline
import s2u3a1_fast_pose_reader as fast
from markerless_tool_pose_v3_2 import rotation_map
from s2u3a_detector_world_b import bind,native_crop

features,solve,packets,err,jaw_labels=baseline.features,baseline.solve,baseline.packets,baseline.err,baseline.jaw_labels
EQ=cfg.OUT/'solver_equivalence_d2cal_final.json'
REG=cfg.OUT/'solver_final_registration.json'
DLL=cfg.MODEL/'hits_v1.dll'
CODE=cfg.HERE/'s2u3a1_hit_kernel.cpp'


def enable(g):
    g.allowed.add(DLL)
    return g


@lru_cache(maxsize=1)
def kernel():
    reg=cfg.read(REG);cfg.checked(DLL,reg['dll_sha256']);fn=ctypes.CDLL(str(DLL)).recover_hits
    arr=np.ctypeslib.ndpointer
    fp=arr(np.float64,flags='C_CONTIGUOUS');ii=arr(np.int32,flags='C_CONTIGUOUS');i=ctypes.c_int
    fn.argtypes=[fp,fp,ii,i,ii,ii,i,i,ctypes.c_double,fp,fp,fp,fp];fn.restype=None
    return fn


def sparse_hits(mesh,A,b,jaw,k,rz,z,use):
    ids=np.flatnonzero(use&np.isfinite(rz))
    if len(ids)<10:return None
    ids=ids[np.linspace(0,len(ids)-1,min(64,len(ids)),dtype=int)]
    y,x=[np.ascontiguousarray(v,dtype=np.int32) for v in np.unravel_index(ids,rz.shape)];n=len(x)
    local=np.zeros((n,3));best=np.full(n,np.inf);side=np.zeros(n);geom=np.zeros(n)
    for s,v,f in mesh.meshes:
        sn,cs=np.sin(s*jaw/2),np.cos(s*jaw/2);rot=A@np.array([[cs,-sn,0],[sn,cs,0],[0,0,1.]])
        xyz=v@rot.T+(A@mesh.pin+b)
        q=np.divide(1.,xyz[:,2],out=np.zeros(len(v)),where=xyz[:,2]>1e-5)
        uv=k[2:]-xyz[:,:2]*q[:,None]*k[:2]
        kernel()(np.column_stack((uv,q)),np.ascontiguousarray(v,dtype='f8'),f,len(f),x,y,n,s,fast.FACTOR,best,side,geom,local)
    if not np.allclose(best,np.asarray(rz)[y,x],rtol=0,atol=1e-9):return None
    return local,side,z[y,x].astype(float)-(best-geom)


class Escaped(np.ndarray):
    """Local support array retaining the true native full-field silhouette for IoU/gates."""


def bounded_render(mesh,R,t,j,k,roi,size):
    try:return fast.render_roi(mesh,R,t,j,k,roi,size)
    except fast.OutsideROI:
        x,y,r,b=roi;full=mesh.render(R,t,j,k);local=full[y:b,x:r].view(Escaped)
        local.full=full;local.window=np.s_[y:b,x:r];local.exterior=int(np.isfinite(full).sum()-np.isfinite(local).sum())
        return local


def iou(mask,rz):
    if not isinstance(rz,Escaped):return fast.iou(mask,rz)
    sil=np.isfinite(np.asarray(rz))
    return float((mask&sil).sum()/max(1,(mask|sil).sum()+rz.exterior))


def gate(rgb,z,intr,tcp,tips,v,a,rz,*,rank,surface_crop):
    if isinstance(rz,Escaped):
        vf=np.zeros(rz.full.shape,bool);af=np.zeros_like(vf);vf[rz.window]=v;af[rz.window]=a
        v,a,rz=vf,af,rz.full;surface_crop,_=native_crop(intr)
    return fast.gate(rgb,z,intr,tcp,tips,v,a,rz,rank=rank,surface_crop=surface_crop)


def trf(fun,x0,*,jac,bounds,method,loss,x_scale,max_nfev):
    # Same bounded TRF function and exact dense SVD used by scipy.optimize.least_squares.
    lb,ub=bounds
    assert method=='trf' and loss in ('soft_l1','linear') and np.all(lb<ub) and np.all((lb<=x0)&(x0<=ub))
    x=make_strictly_feasible(x0,lb,ub);f=fun(x);J=jac(x)
    if not np.isfinite(f).all() or J.shape!=(f.size,x.size):raise ValueError('invalid optical least squares')
    res=trf_bounds(fun,jac,x,f,J,lb,ub,1e-8,1e-8,1e-8,max_nfev,x_scale,construct_loss_function(len(f),loss,1.),'exact',{},0)
    res.success=res.status>0
    return res


def refine(local,image,k,R,t):
    centre=local.mean(0);rel0=local-centre;tcp0=R@centre+t;n=len(local);eye=np.eye(3)
    def pair(x):
        dR,J=rotation_map(x[:3],False);rel=rel0@(dR@R).T;xyz=rel+tcp0+x[3:]
        if np.any(xyz[:,2]<=1e-6):raise ValueError('nonpositive_camera_z')
        uv=xyz[:,:2]/xyz[:,2,None];Jx=np.empty((n,3,6));rx,ry,rz=rel.T
        Jx[:,0,:3]=rz[:,None]*J[1]-ry[:,None]*J[2]
        Jx[:,1,:3]=rx[:,None]*J[2]-rz[:,None]*J[0]
        Jx[:,2,:3]=ry[:,None]*J[0]-rx[:,None]*J[1]
        Jx[:,:,3:]=eye
        dp=-k[:2,None]/xyz[:,2,None,None]*(Jx[:,:2]-uv[:,:,None]*Jx[:,2:3])
        return (k[2:]-k[:2]*uv-image).ravel(),dp.reshape(-1,6)
    fun,jac=fast.callbacks(pair);bounds=np.r_[[.65]*3,[.006]*3]
    fit=trf(fun,np.zeros(6),jac=jac,bounds=(-bounds,bounds),method='trf',loss='soft_l1',x_scale=fast.SCALES[:6],max_nfev=55)
    if fit.success:
        A=rotation_map(fit.x[:3],False)[0]@R
        return A,tcp0+fit.x[3:]-A@centre


class Reader(fast.Reader):
    _estimate=bind(fast.Reader._estimate,refine_seed=refine,least_squares=trf,render_roi=bounded_render,iou=iou,hits=sparse_hits,gate=gate)


def models():
    geo,nets,slow,_,sig=baseline.models()
    quick={v:Reader(geo[0],geo[1],s) for v,s in zip(cfg.VIEWS,(384,512))}
    return geo,nets,slow,quick,sig


def sources():
    return {cfg.key(p):cfg.sha(p) for p in (Path(__file__),CODE,cfg.HERE/'s2u3a1_fast_pose_reader.py',cfg.HERE/'s2u3a1_pose_eval.py')}


def register():
    enable(cfg.start('cal'));old=cfg.read(baseline.EQ);assert old['passed'] and not (cfg.OUT/'val_started.json').exists()
    import scipy
    cfg.put(REG,dict(prior_equivalence=cfg.sha(baseline.EQ),protocol=cfg.sha(cfg.PROTO),sources=sources(),dll_sha256=cfg.sha(DLL),
        scipy=scipy.__version__,cal_only=True,review='1197/1405 HD RGB-D frames triggered whole fit restart. Retain native full-field denominator for each escaped hypothesis, without restarting other seeds. Frozen solver loss, TRF implementation, tolerances, both gates unchanged. Scalar C++ correspondence loop visits the same 64 pixels and all faces with identical depth offset/tie rules.',
        acceptance='Same complete 4 x 1405 gate; no further optimization after final cal, no D2_val access before frozen receipts.'))


def check_equivalence():
    e=cfg.read(EQ);r=cfg.read(REG)
    assert r['sources']==sources() and e['sources']==r['sources'] and r['dll_sha256']==cfg.sha(DLL)
    assert e['protocol']==cfg.sha(cfg.PROTO) and e['passed'] and all(x['passed'] for x in e['summary'].values()) and len(e['summary'])==4
    return cfg.sha(EQ)


def main(mode):
    if mode=='register':return register()
    def start(s):
        g=enable(cfg.start(s));r=cfg.read(REG);assert r['sources']==sources() and r['dll_sha256']==cfg.sha(DLL)
        return g
    def put(path,data):
        if path.name=='equivalence_started.json':path=cfg.OUT/'equivalence_final_started.json'
        if path==EQ or path.name=='equivalence_final_started.json':data.update(sources=sources(),final_registration=cfg.sha(REG))
        cfg.put(path,data)
    ctx=SimpleNamespace(**(vars(cfg)|dict(start=start,put=put)))
    fn=baseline.calibration if mode=='cal' else baseline.probe_score
    assert mode in ('cal','probe')
    with torch.inference_mode():bind(fn,cfg=ctx,models=models,EQ=EQ,check_equivalence=check_equivalence)()


if __name__=='__main__':main(sys.argv[1])
