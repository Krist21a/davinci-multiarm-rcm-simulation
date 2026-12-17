"""One opening and physical reseat at the screened position, before the original traction probe."""
import numpy as np

import bilateral_reseat_policy as policy
from phase4_challenge_fixture import require

POSITION = (4.,1.5)


def correction(snapshot,cfg,layer,max_mm):
    """Use the existing two-face geometric test. A projected point never establishes a hold."""
    require(cfg['depth_mm']==3.45 and cfg['shift_mm']==1.3375 and layer==.000575,'wrong entry')
    with np.load(snapshot,allow_pickle=False) as z:
        u,v,tcp = z['u'],z['v'],z['tcp']
        nodes = z['nodes'].reshape(14,24,3)
        meshes = [(z[k],z[k+'_faces']) for k in policy.geometry.FACES]
    depth,shift = POSITION
    delta = (depth-cfg['depth_mm'])*u+(shift-cfg['shift_mm'])*v
    require(0.<np.linalg.norm(delta)<=min(.70,max_mm)+1.e-10,'unreachable correction')
    edge = nodes[:,0]
    points = nodes[:13].reshape(-1,3)
    valid = np.flatnonzero((points@v>=edge[0]@v)&(points@v<=edge[-1]@v))
    audit = policy.geometry.audit
    deep = valid[audit.edge_depths(edge,points[valid],u,v)>=2.5]
    possible = []
    for i in deep:
        target = points[i]-.001*delta
        try:
            top,bottom = [audit.inner_face([target],tcp[:,1],m,f,sign)[0]
                          for (m,f),sign in zip(meshes,(1,-1),strict=True)]
        except ValueError as exc:
            if str(exc)!='missing opposing jaw triangle':
                raise
            continue
        if 0.<top+bottom<layer and min(top,bottom)>=-layer/2:
            possible.append(int(i))
    require(len(possible)>=3,'no third deep opportunity')
    return dict(depth_mm=depth,shift_mm=shift,delta_mm=delta.tolist(),projected_ids=possible)
