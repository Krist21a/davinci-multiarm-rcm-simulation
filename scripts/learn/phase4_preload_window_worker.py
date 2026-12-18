"""Probe every adjacent tile on exactly the same pixels. No future frames or labels."""
from unittest.mock import patch

OFFSETS = [(x,y) for y in (-1,0,1) for x in (-1,0,1)]


if __name__=='__main__':
    from phase4_preload_reference_worker import canonical,measure,paths
    import s2q2_pipe_v1 as io
    import s2u3b_slit_net_v5 as model

    receive,origin = io.receive,model.origin
    pending = []
    # Packets contain successive entries from a flat image-major, offset-minor sequence.
    def inputs(stream):
        if pending:
            raise ValueError('unconsumed input')
        packet = receive(stream)
        if packet is not None:
            pending.extend(packet[1])
        return packet

    def registered(logits,size):
        if size!=128 or not pending:
            raise ValueError('unexpected detector')
        value = canonical(origin(logits,size))
        x,y = OFFSETS[index%9]
        value[:,0] += x
        value[:,1] += y
        if not bool(((value>=0)&(value<=384)).all()):
            raise ValueError('outside captured image')
        return value

    index = 0
    def trace(reader,decoded,depth,k,observe,witness):
        global index
        rgb,z = pending.pop(0)
        if depth is not z:
            raise ValueError('wrong depth')
        item = measure(reader,decoded,rgb,z,k,observe)
        index += 1
        return item

    with (patch.object(model,'origin',registered),patch.object(io,'receive',inputs),
          patch.object(paths,'record',trace)):
        paths.main()
