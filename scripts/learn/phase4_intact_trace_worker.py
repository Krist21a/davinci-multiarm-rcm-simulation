"""Inspect the same measured wide rays with and without the frozen intact-depth estimate."""
from unittest.mock import patch

import numpy as np

import phase4_reference_paths as paths
from phase4_reference_canonical_worker import canonical
from phase4_surface_reference_worker import corrected


def compare(reader,decoded,rgb,z,k,observe,witness):
    estimate = corrected(decoded,rgb,z)
    before = paths_record(reader,decoded,z,k,observe,witness)
    after = paths_record(reader,decoded,estimate,k,observe,witness)
    _,_,_,_,offset,mask,_,_ = decoded
    neighbours = []
    for ray in after['path']:
        if ray['allowed']:
            continue
        x,y = ray['pixel']
        a,b = np.array([x,y])+offset
        assert 1<=x<127 and 1<=y<127
        region = np.s_[b-1:b+2,a-1:a+2]
        neighbours.append(dict(pixel=ray['pixel'],rgb=rgb[region].tolist(),depth=z[region].tolist(),
                               labels=mask[y-1:y+2,x-1:x+2].tolist(),after=estimate[region].tolist()))
    return dict(before=before,after=after,neighbours=neighbours)


paths_record = paths.record


if __name__=='__main__':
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
