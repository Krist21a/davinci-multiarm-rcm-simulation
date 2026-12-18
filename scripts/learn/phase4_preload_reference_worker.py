"""Separate missing bilateral stations from downstream reference ray failures. Pixels only."""
from unittest.mock import patch
import numpy as np

from phase4_reference_adapter_worker import reference
from phase4_reference_canonical_worker import canonical
from phase4_surface_reference_worker import corrected
import phase4_reference_paths as paths


def measure(reader,decoded,rgb,z,k,observe):
    estimated = corrected(decoded,rgb,z)
    result = reference(reader.read_geometry,decoded,estimated,k,work=False,prior=None,rgb=rgb,raw=z)
    # Projected ray interpolation starts only after both station validity and the bank test.
    _,v = observe(reader.read_geometry,decoded,estimated,k,work=False,prior=None)
    pts,r = v['pts'],v['r']
    masks = reader.geometry.optical.paired_banks(v['mask'],pts,r)
    stations = []
    for j in range(6):
        visible = v['vis'][3+2*j:5+2*j]
        cycle = v['cycle'][j]
        before = bool(visible.all() and (cycle<=1.5).all() and masks[j])
        plane = np.isfinite(v['lifted'][j]).all(1).tolist() if before else None
        good = bool(v['valid'][j])
        if good!=(before and all(plane)):
            raise ValueError('unexpected station rule')
        stations.append(dict(visible=visible.tolist(),cycle=[float(d) if np.isfinite(d) else None for d in cycle],
                             mask=bool(masks[j]),plane=plane,valid=good))
    return dict(uncut=bool(result['uncut']),reason=result['reason'],stations=stations,origin=v['off'].tolist())


if __name__=='__main__':
    import s2q2_pipe_v1 as io
    import s2u3b_slit_net_v5 as model
    receive,origin = io.receive,model.origin
    pending = []

    def inputs(stream):
        if pending:
            raise ValueError('unused optical frame')
        packet = receive(stream)
        if packet is not None:
            pending.extend(packet[1])
        return packet

    def trace(reader,decoded,depth,k,observe,witness):
        rgb,z = pending.pop(0)
        if z is not depth:
            raise ValueError('wrong depth')
        return measure(reader,decoded,rgb,z,k,observe)

    def registered(logits,size):
        if size!=128:
            raise ValueError('wrong size')
        return canonical(origin(logits,size))

    with (patch.object(model,'origin',registered),patch.object(io,'receive',inputs),
          patch.object(paths,'record',trace)):
        paths.main()
