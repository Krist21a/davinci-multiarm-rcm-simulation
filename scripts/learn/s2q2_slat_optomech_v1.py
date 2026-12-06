"""Static frontoparallel cuboid layer, in the saved REVIEW camera coordinate system."""
import math

import numpy as np


SIZE=np.array([.00068,.00108,.00012])
W,H=1280,960
F=640/math.tan(math.radians(35))
FAR=.3


def center(uv,front):
    x,y=uv
    return np.array([(W/2-x-.5)*front/F,(H/2-y-.5)*front/F,front+SIZE[2]/2])


def ray_depth(uv,c):
    ray=np.r_[([W/2,H/2]-np.asarray(uv)-.5)/F,1.]
    low,high=c-SIZE/2,c+SIZE/2
    # Intersect the camera ray with all three slabs, including parallel rays.
    moving=np.abs(ray)>1e-14
    if np.any(~moving&((low>0)|(high<0))):return np.inf
    a=low[moving]/ray[moving];b=high[moving]/ray[moving]
    enter=float(np.minimum(a,b).max());leave=float(np.maximum(a,b).min())
    return enter if 0<enter<=leave else np.inf


class Camera:
    def __init__(self,s):
        self.s=s;self.time=s.getSimulationTime()
        assert s.getSimulationState()==s.simulation_stopped
        self.eye=s.createVisionSensor(1+2+4+64+128,[W,H,0,0],[.001,FAR,math.radians(70),.004,0,0,0,0,0,0,0])
        s.setObjectMatrix(self.eye,-1,np.eye(3,4).flatten().tolist())
        self.obj=s.createPrimitiveShape(s.primitiveshape_cuboid,SIZE.tolist(),0)
        s.setObjectInt32Param(self.obj,s.shapeintparam_static,1)
        s.setObjectInt32Param(self.obj,s.shapeintparam_respondable,0)
        props=s.getObjectSpecialProperty(self.obj)
        s.setObjectSpecialProperty(self.obj,(props|s.objectspecialproperty_renderable)&~s.objectspecialproperty_collidable)
        s.setObjectInt32Param(self.eye,s.visionintparam_entity_to_render,self.obj)
        assert s.getObjectInt32Param(self.eye,s.visionintparam_entity_to_render)==self.obj
        assert s.getObjectInt32Param(self.obj,s.shapeintparam_static)==1 and not s.getObjectInt32Param(self.obj,s.shapeintparam_respondable)
        assert not s.getObjectSpecialProperty(self.obj)&s.objectspecialproperty_collidable
        assert list(s.getVisionSensorRes(self.eye))==[W,H]
        assert abs(s.getObjectFloatParam(self.eye,s.visionfloatparam_perspective_angle)-math.radians(70))<1e-6
        for component in (s.colorcomponent_ambient_diffuse,s.colorcomponent_specular):
            s.setShapeColor(self.obj,None,component,[0.,0.,0.])

    def render(self,uv,front,tint):
        s=self.s;c=center(uv,front);M=np.column_stack((np.eye(3),c))
        s.setObjectMatrix(self.obj,-1,M.flatten().tolist())
        assert np.allclose(np.asarray(s.getObjectMatrix(self.obj,-1)).reshape(3,4),M,rtol=0,atol=1e-7)
        s.setShapeColor(self.obj,None,s.colorcomponent_emission,(np.asarray(tint)/255.).tolist())
        s.handleVisionSensor(self.eye)
        raw,sz=s.getVisionSensorImg(self.eye);buf,dz=s.getVisionSensorDepth(self.eye,1)
        assert list(sz)==list(dz)==[W,H] and s.getSimulationTime()==self.time and s.getSimulationState()==s.simulation_stopped
        im=np.frombuffer(raw,np.uint8).reshape(H,W,3)[::-1];depth=np.frombuffer(buf,'<f4').reshape(H,W)[::-1]
        keep=np.isfinite(depth)&(depth>0)&(depth<FAR-.001)
        y,x=np.nonzero(keep);assert 6<=len(y)<=160 and np.max(np.abs(x-uv[0]))<=12 and np.max(np.abs(y-uv[1]))<=12
        assert keep[uv[1],uv[0]] and abs(float(depth[uv[1],uv[0]])-front)<.00005
        return im,depth,keep,c
