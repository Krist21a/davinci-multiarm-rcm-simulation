"""Independent wall depth at the transported left ray. No image or command history."""
from unittest.mock import patch

import numpy as np

import phase4_hold_face_worker as primary
from phase4_plain_read import wall

LIFT = primary.lift


def wall_samples(reader,image,xy,k,valid,xyz,mask):
    """Report missing depths only. The coordinates and both flow vetoes stay fixed."""
    rgb,z = image
    missing = np.zeros_like(valid)
    missing[:,0] = valid[:,0]&~np.isfinite(xyz[:,0]).all(1)
    skin = wall(rgb)&np.isfinite(z)&(z>0.)
    values = reader.lift(skin,z,xy,k,missing)
    result = []
    for i in np.flatnonzero(missing[:,0]):
        point = xy[i,0]
        if not (np.isfinite(point).all() and (point>=0.).all()
                and (point<=np.asarray(z.shape[::-1])-1).all()):
            continue
        u,v = np.rint(point).astype(int)
        sample = values[i,0]
        on = bool(skin[v,u])
        ok = bool(on and np.isfinite(sample).all() and abs(sample[2]-z[v,u])<=.003)
        result.append(dict(row=int(i)+4,pixel=point.tolist(),on_wall=on,on_mask=bool(mask[v,u]==1),
                    centre_m=float(z[v,u]),xyz=sample.tolist() if ok else None))
    return result


def measure(observer,reader,assets,frames,k,locator):
    observations = []
    def inspect(r,mask,image,xy,intrinsic,valid):
        xyz,facts = LIFT(r,mask,image,xy,intrinsic,valid)
        if image is frames[1] and image is not frames[0] and len(observations)==1:
            observations.append(wall_samples(r,image,xy,intrinsic,valid,xyz,mask))
        else:
            observations.append([])
        return xyz,facts
    with patch.object(primary,'lift',inspect):
        response = primary.measure(observer,reader,assets,frames,k,locator)
    if response['current'] is not None and response['current']['measurement']['action']=='missing':
        return dict(response,wall_samples=observations[1])
    return response


if __name__=='__main__':
    contour = primary.contour
    locator = contour.Localizer(contour.load_profile(contour.MODEL.read_bytes(),contour.PIN))
    with patch.object(primary.local,'measure',measure):
        primary.local.serve(locator)
