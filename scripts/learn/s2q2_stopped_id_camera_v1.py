from contextlib import contextmanager
import math

import numpy as np


@contextmanager
def probe(s,base,R,t,xy):
    assert s.getSimulationState()==s.simulation_stopped and s.getSimulationTime()==0
    M=np.column_stack((R,t));x,y=np.asarray(xy,dtype=int).T
    assert np.all((x>=0)&(x<1280)&(y>=0)&(y<960))
    before=s.getObjectMatrix(base,-1);res=s.getVisionSensorRes(base);mode0=s.getObjectInt32Param(base,s.visionintparam_render_mode)
    (cam,)=s.copyPasteObjects([base],0)
    assert cam!=base
    try:
        s.setObjectParent(cam,-1,True);s.setIntArray2Property(cam,'resolution',[1280,960]);s.setExplicitHandling(cam,1);s.setObjectMatrix(cam,-1,M.ravel().tolist())
        assert np.allclose(np.asarray(s.getObjectMatrix(cam,-1)).reshape(3,4),M,rtol=0,atol=2e-7)
        assert list(s.getVisionSensorRes(cam))==[1280,960] and abs(s.getObjectFloatParam(cam,s.visionfloatparam_perspective_angle)-math.radians(70))<1e-6
        for param in (s.visionfloatparam_near_clipping,s.visionfloatparam_far_clipping):assert s.getObjectFloatParam(cam,param)==s.getObjectFloatParam(base,param)
        def sample(mode,entity=-1):
            assert mode in (0,2);s.setObjectInt32Param(cam,s.visionintparam_render_mode,mode);s.setObjectInt32Param(cam,s.visionintparam_entity_to_render,entity)
            assert s.getObjectInt32Param(cam,s.visionintparam_render_mode)==mode and s.getObjectInt32Param(cam,s.visionintparam_entity_to_render)==entity
            s.handleVisionSensor(cam);a,rs=s.getVisionSensorImg(cam);b,ds=s.getVisionSensorDepth(cam,1)
            assert list(rs)==list(ds)==[1280,960] and s.getSimulationState()==s.simulation_stopped and s.getSimulationTime()==0
            return np.frombuffer(a,np.uint8).reshape(960,1280,3)[959-y,x].copy(),np.frombuffer(b,'<f4').reshape(960,1280)[959-y,x].copy()
        yield sample
    finally:
        s.removeObjects([cam]);assert s.getObjectMatrix(base,-1)==before and s.getVisionSensorRes(base)==res and s.getObjectInt32Param(base,s.visionintparam_render_mode)==mode0
