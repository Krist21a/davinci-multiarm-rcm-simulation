from contextlib import contextmanager

import numpy as np

import s2q2_dual_render_v1 as render


@contextmanager
def plane(s,vertices,tint):
    assert s.getSimulationState()==s.simulation_stopped and s.getSimulationTime()==0
    vertices=np.asarray(vertices,dtype=float);assert vertices.shape==(4,3)
    h=render.mesh(s,vertices,[(0,2,1),(0,3,2)])
    try:
        s.setObjectSpecialProperty(h,s.objectspecialproperty_renderable)
        for c in (s.colorcomponent_ambient_diffuse,s.colorcomponent_specular):s.setShapeColor(h,None,c,[0.,0.,0.])
        s.setShapeColor(h,None,s.colorcomponent_emission,(np.asarray(tint)/255.).tolist())
        local,indices=s.getShapeMesh(h)[:2];M=np.asarray(s.getObjectMatrix(h,-1)).reshape(3,4)
        world=np.asarray(local).reshape(-1,3)@M[:,:3].T+M[:,3]
        distances=np.linalg.norm(vertices[:,None]-world[None,:],axis=2)
        actual=world[distances.argmin(axis=1)];error=float(distances.min(axis=1).max())
        assert error<2e-6 and len(set(distances.argmin(axis=1)))==4
        assert s.getObjectInt32Param(h,s.shapeintparam_static)==1 and s.getObjectInt32Param(h,s.shapeintparam_respondable)==0
        yield h,actual
    finally:
        s.removeObjects([h]);assert s.getSimulationState()==s.simulation_stopped and s.getSimulationTime()==0
