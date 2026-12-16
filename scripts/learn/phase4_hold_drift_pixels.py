"""Record the original (unfiltered) HOLD coordinates. No world position or labels."""
from unittest.mock import patch

import numpy as np

import phase4_hold_flow as previous

original = previous.predicates


def record(reader,reference,current,prediction):
    result,xyz = original(reader,reference,current,prediction)
    xy,visible,_ = reader.unpack(prediction)
    fwd,bwd = (prediction[k][0].float().cpu().numpy() for k in ('forward','backward'))
    tracked,accepted = reader.track(reference[0],xy,fwd,bwd,reference[1],visible)
    def points(array):
        return [[p.tolist() if np.isfinite(p).all() else None for p in row] for row in array]
    result['pixels'] = dict(origin=points(reference[0]),current=points(xy),track=points(tracked),
                            common=(reference[1]&visible).tolist(),accepted=accepted.tolist())
    return result,xyz


if __name__=='__main__':
    with patch.object(previous,'predicates',record):
        previous.run()
