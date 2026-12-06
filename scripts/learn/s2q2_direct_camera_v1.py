from contextlib import contextmanager
import math

import numpy as np


@contextmanager
def passive(s,base):
    before=s.getObjectMatrix(base,-1);res=s.getVisionSensorRes(base);stamp=s.getSimulationTime()
    copied,=s.copyPasteObjects([base],0)
    assert copied!=base
    try:
        assert s.getObjectType(copied)==s.object_visionsensor_type
        s.setObjectParent(copied,-1,True);s.setIntArray2Property(copied,'resolution',[1280,960]);s.setExplicitHandling(copied,1)
        assert list(s.getVisionSensorRes(copied))==[1280,960]
        assert abs(s.getObjectFloatParam(copied,s.visionfloatparam_perspective_angle)-math.radians(70))<1e-6
        for param in (s.visionfloatparam_near_clipping,s.visionfloatparam_far_clipping):assert s.getObjectFloatParam(copied,param)==s.getObjectFloatParam(base,param)
        def snap(R,t,entity=-1):
            M=np.column_stack((R,t));s.setObjectMatrix(copied,-1,M.flatten().tolist());s.setObjectInt32Param(copied,s.visionintparam_entity_to_render,entity)
            actual=np.array(s.getObjectMatrix(copied,-1)).reshape(3,4);assert np.allclose(actual,M,atol=2e-7,rtol=0) and s.getObjectInt32Param(copied,s.visionintparam_entity_to_render)==entity
            s.handleVisionSensor(copied);a,rs=s.getVisionSensorImg(copied);b,ds=s.getVisionSensorDepth(copied,1)
            assert list(rs)==list(ds)==[1280,960] and s.getSimulationTime()==stamp
            return np.frombuffer(a,np.uint8).reshape(960,1280,3)[::-1].copy(),np.frombuffer(b,'<f4').reshape(960,1280)[::-1].copy()
        yield snap
    finally:
        s.removeObjects([copied]);assert s.getObjectMatrix(base,-1)==before and list(s.getVisionSensorRes(base))==list(res) and s.getSimulationTime()==stamp
