"""Reconstruct per-segment ray counts from the full optical trace, without the live adapter."""
from unittest.mock import patch

import phase4_entry_interpolation_worker as interpolation
import phase4_entry_witness_worker as witness_worker
import phase4_reference_paths as paths


def counts(rays):
    result = []
    if not rays:
        return result
    for index in (0,1):
        part = [r for r in rays if r['segment']==index]
        if not part:
            raise ValueError('missing segment')
        samples = [r['samples'] for r in part if r['samples']]
        bad = sum(abs(r['samples']['axis']-r['expected'])>.002 if r['samples']
                  else bool(r['fail']) for r in part)
        changed = sum(abs(s['axis']-s['nearest'])>1.e-10 for s in samples)
        result.append(dict(rays=len(samples),changed=int(changed),bad=int(bad)))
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
        assert z is depth
        with patch.object(witness_worker,'trace_path',interpolation.interior):
            result = witness_worker.compare(reader,decoded,rgb,z,k,observe,witness)
        return dict(parts=counts(result['path']))

    def registered(logits,size):
        assert size==128
        return canonical(origin(logits,size))

    with (patch.object(model,'origin',registered),patch.object(io,'receive',inputs),
          patch.object(paths,'record',trace)):
        paths.main()
