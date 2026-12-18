"""Inspect registered scales from one retained optical self-pair, never physical labels."""
from unittest.mock import patch
import numpy as np

from phase4_preload_reference_worker import canonical,measure,paths
import phase4_reference_scales as scales


if __name__=='__main__':
    import s2q2_pipe_v1 as io
    import s2u3b_slit_net_v5 as model
    receive,origin = io.receive,model.origin
    original = model.SlitLipTrackNetV5.forward
    queue,estimates = [],[]

    def inputs(stream):
        if queue or estimates:
            raise ValueError('unused optical frame')
        packet = receive(stream)
        if packet is not None:
            queue.extend(packet[1])
        return packet

    def registered(logits,size):
        if size!=128:
            raise ValueError('unexpected crop')
        return canonical(origin(logits,size))

    def forward(net,ref,cur,k):
        if estimates or not queue:
            raise ValueError('repeated detection')
        native = original(net,ref,cur,k)
        run = original.__get__(net,type(net))
        estimates.extend(scales.estimate(model,run,ref,cur,k,native,s) for s in scales.SCALES)
        estimates.append(scales.pool(estimates))
        return native

    def trace(reader,decoded,depth,k,observe,witness):
        rgb,z = queue.pop(0)
        if depth is not z:
            raise ValueError('different depth')
        results,points = [],[]
        for i,p in enumerate(estimates):
            item = next(reader.decode(p))
            if i==scales.NATIVE and not all(np.array_equal(a,b) for a,b in zip(decoded,item,strict=True)):
                raise ValueError('different original decode')
            results.append(measure(reader,item,rgb,z,k,observe))
            points.append(item[0][3:]+item[4])
        estimates.clear()
        values = np.asarray(points)
        if not np.isfinite(values).all():
            raise ValueError('invalid position')
        return dict(predictions=results,points=values.tolist())

    with (patch.object(model,'origin',registered),patch.object(io,'receive',inputs),
          patch.object(model.SlitLipTrackNetV5,'forward',forward),patch.object(paths,'record',trace)):
        paths.main()
