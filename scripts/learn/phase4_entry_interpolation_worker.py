"""Sample only measured, homogeneous, class-zero interior support at the projected reference ray."""
from unittest.mock import patch

import numpy as np

import phase4_reference_paths as paths
import phase4_entry_witness_worker as trace_reader

MODES = ('nearest','bilinear','axis')
BASE = trace_reader.trace_path


def sample(xy,raw,depth,label,rgb,mode):
    # Nearest is the centre of a 3 by 3 patch. XY is the offset in pixel units.
    if mode not in MODES or not np.isfinite(xy).all() or max(abs(xy))>.5:
        raise ValueError('unsupported interior footprint')
    ref = float(depth[1,1])
    if mode=='nearest' or not (0.<raw[1,1]<.30 and 0.<ref<.30 and (label==0).all()):
        return ref
    delta = np.abs(xy)
    if mode=='axis':
        axis = int(np.argmax(delta))
        delta[1-axis] = 0.
    dx,dy = delta
    x,y = np.sign(xy).astype(int)
    weights = np.array([(1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy])
    keep = weights>0.
    points = np.array([[1,1],[1,1+x],[1+y,1],[1+y,1+x]])[keep]
    area = tuple(points.T)
    values = depth[area].astype(float)
    original = raw[area].astype(float)
    if (not np.all(rgb[area]==rgb[1,1]) or not np.all((original>0.)&(original<.30))
            or not np.all((values>0.)&(values<.30)) or np.ptp(original)>.002 or np.ptp(values)>.002):
        return ref
    return float(values@weights[keep])


def interior(loc,rgb,z,forward_pixel):
    rays = BASE(loc,rgb,z,forward_pixel)
    for r in rays:
        x,y = r['pixel']
        r['samples'] = {}
        if not (1<=x<127 and 1<=y<127) or r.get('label')!=0 or (r['segment']==0 and r['step']==0):
            continue
        delta = np.array(r['xy'])-[x,y]
        a,b = loc['off']+[x,y]
        region = np.s_[y-1:y+2,x-1:x+2]
        image = np.s_[b-1:b+2,a-1:a+2]
        args = z[image],loc['depth'][region],loc['mask'][region],rgb[image]
        for mode in MODES:
            r['samples'][mode] = sample(delta,*args,mode)
    return rays


def compare(*args):
    with patch.object(trace_reader,'trace_path',interior):
        result = trace_reader.compare(*args)
    paths_seen = result.pop('path')
    tests = {}
    for mode in MODES:
        bad = changed = 0
        for ray in paths_seen:
            values = ray['samples']
            if not values:
                bad += int(bool(ray['fail']))
                continue
            nearest = values['nearest']
            assert abs(1000*(nearest-ray['expected'])-ray['delta_mm'])<1.e-8
            bad += int(abs(values[mode]-ray['expected'])>.002)
            changed += int(abs(values[mode]-nearest)>1.e-10)
        tests[mode] = dict(intact=bool(paths_seen) and not bad,bad=bad,changed=changed)
    assert tests['nearest']['intact']==result['accepted']
    return dict(stage=result['stage'],reason=result['reason'],rays=len(paths_seen),tests=tests)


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
