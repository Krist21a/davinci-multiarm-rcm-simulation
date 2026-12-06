"""Render immutable sheet and optional world-fixed slat as separate metric depth layers."""
import math

import numpy as np


def camera(s):
    h=s.createVisionSensor(1+2+4+64+128,[1280,960,0,0],[.002,.3,math.radians(70),.004,0,0,0,0,0,0,0])
    assert s.getSimulationState()==s.simulation_stopped
    return h


def depth(s,h,obj,R,t):
    M=np.column_stack((R,t))
    s.setObjectMatrix(h,-1,M.flatten().tolist())
    assert np.allclose(np.asarray(s.getObjectMatrix(h,-1)).reshape(3,4),M,atol=2e-7,rtol=0)
    s.setObjectInt32Param(h,s.visionintparam_entity_to_render,obj)
    assert s.getObjectInt32Param(h,s.visionintparam_entity_to_render)==obj
    s.handleVisionSensor(h);raw,size=s.getVisionSensorDepth(h,1)
    assert list(size)==[1280,960] and s.getSimulationState()==s.simulation_stopped
    z=np.frombuffer(raw,'<f4').reshape(960,1280)[::-1].copy()
    return np.where((z>0)&(z<.299),z,np.float32(np.inf))


def mesh(s,points,faces):
    xyz=np.asarray(points).reshape(-1,3)
    used,remap=np.unique(np.asarray(faces).ravel(),return_inverse=True)
    h=s.createMeshShape(0,0,xyz[used].ravel().tolist(),remap.tolist())
    s.setObjectInt32Param(h,s.shapeintparam_static,1)
    s.setObjectInt32Param(h,s.shapeintparam_respondable,0)
    vertices,indices=s.getShapeMesh(h)[:2];M=np.asarray(s.getObjectMatrix(h,-1)).reshape(3,4)
    actual=np.array(vertices).reshape(-1,3)@M[:,:3].T+M[:,3]
    dist=np.linalg.norm(actual[:,None]-xyz[used][None,:],axis=2)
    nearest=used[dist.argmin(1)]
    assert dist.min(1).max()<2e-6
    assert sorted(map(tuple,np.sort(nearest[np.asarray(indices).reshape(-1,3)],axis=1)))==sorted(map(tuple,np.sort(faces,axis=1)))
    return h


def composite(raw,rgb,old,new):
    # Only retain measured non-sheet scene pixels. A disoccluded old sheet has no known background.
    old_seen=np.isfinite(old)&(np.abs(raw-old)<=.0015)
    inconsistent=np.isfinite(old)&(raw>old+.0015)
    hidden=old_seen|inconsistent
    # Where the old sheet hid the scene, a farther new sheet is not guaranteed to be first-hit.
    known_new=np.isfinite(new)&np.where(hidden,new<=raw+.0015,new<raw)
    unknown=hidden&~known_new
    out=rgb.copy();z=raw.copy()
    out[known_new]=[219,107,122];z[known_new]=new[known_new]
    out[unknown]=0;z[unknown]=0
    return out,z,unknown,old_seen,inconsistent
