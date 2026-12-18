"""Trace decisions of the deployed wide intact-reference reader, without changing its rays."""
from unittest.mock import patch

import numpy as np

import phase4_reference_paths as paths


def trace_path(loc,rgb,z,forward_pixel):
    uv,centres,K = loc['uv'],loc['centres'],loc['K']
    mask,depth,off = loc['mask'],loc['depth'],loc['off']
    size = len(mask)
    rays = []
    for i in (0,1):
        length = np.linalg.norm(uv[i+1]-uv[i])
        f = np.linspace(0,1,1+max(2,int(np.ceil(length))))[:,None]
        q = centres[i]*(1-f)+centres[i+1]*f
        image = K[2:]-K[:2]*q[:,:2]/q[:,2,None]
        pixel = np.rint(image).astype(int)
        if i==0:
            pixel[0] = forward_pixel(image)
        for j,((x,y),p) in enumerate(zip(pixel,image,strict=True)):
            r = dict(segment=i,step=j,pixel=[int(x),int(y)],xy=p.tolist(),expected=float(q[j,2]))
            rays.append(r)
            if not (0<=x<size and 0<=y<size):
                r.update(fail='outside')
                continue
            label = int(mask[y,x])
            delta = float(depth[y,x]-q[j,2])
            r.update(label=label,delta_mm=1000.*delta,
                     fail='mask' if label not in (0,2,3) else ('depth' if abs(delta)>.002 else None))
            if r['fail'] and 1<=x<size-1 and 1<=y<size-1:
                a,b = off+[x,y]
                area = np.s_[b-1:b+2,a-1:a+2]
                r.update(rgb=rgb[area].tolist(),raw=z[area].tolist(),
                         corrected=depth[y-1:y+2,x-1:x+2].tolist(),labels=mask[y-1:y+2,x-1:x+2].tolist())
    return rays


def compare(reader,decoded,rgb,z,k,observe,witness):
    from phase4_entry_raster_worker import forward_pixel,project_reference
    from phase4_surface_reference_worker import corrected
    estimate = corrected(decoded,rgb,z)
    geom = project_reference(reader.read_geometry,decoded,estimate,k,work=False,prior=None)
    _,loc = observe(reader.read_geometry,decoded,estimate,k,work=False,prior=None)
    result = dict(accepted=bool(geom['uncut']),reason=geom['reason'],offset=loc['off'].tolist(),
                  path=[],stage='other_geometry')
    valid = loc['valid'][:3]
    if not valid.all():
        lost = []
        for j in np.flatnonzero(~valid):
            for b in (0,1):
                point = loc['pts'][j,b]
                dx = loc['cycle'][j,b]
                lost.append(dict(station=int(j),side=b,visible=bool(loc['vis'][3+2*j+b]),
                      cycle=float(dx) if np.isfinite(dx) else None,
                      mask=bool(reader.geometry.optical.old.near_mask(loc['mask']==2+b,point,loc['r'])),
                      plane=bool(np.isfinite(loc['lifted'][j,b]).all())))
        result.update(stations=lost,stage='stations')
    elif loc.get('reason')=='no_aperture':
        if not all(loc['supported'](i,i+1) for i in (0,1)):
            result.update(stage='bank_path')
        else:
            rays = trace_path(loc,rgb,z,forward_pixel)
            errors = [r['fail'] for r in rays if r['fail']]
            result.update(path=rays,stage=errors[0] if errors else 'intact')
    assert result['accepted']==(result['stage']=='intact')
    return result


if __name__=='__main__':
    from phase4_reference_canonical_worker import canonical
    import phase4_entry_raster_worker
    import s2q2_pipe_v1 as io
    import s2u3b_slit_net_v5 as model
    receive,origin = io.receive,model.origin
    pending = []

    def inputs(stream):
        assert not pending
        packet = receive(stream)
        if packet is not None:
            pending.extend(packet[1])
        return packet

    def trace(reader,decoded,depth,k,observe,witness):
        rgb,z = pending.pop(0)
        assert depth is z
        return compare(reader,decoded,rgb,z,k,observe,witness)

    def registered(logits,size):
        assert size==128
        return canonical(origin(logits,size))

    with (patch.object(model,'origin',registered),patch.object(io,'receive',inputs),
          patch.object(paths,'record',trace)):
        paths.main()
