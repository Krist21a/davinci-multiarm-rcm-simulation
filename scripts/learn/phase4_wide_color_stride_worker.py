"""Uniform sensor response in an isolated, shared-current, stride-aligned diagnostic."""
from itertools import product
from unittest.mock import patch

import numpy as np

import phase4_wide_stride_worker as stride

track = stride.track
NATIVE = track.optics.response
PHASE = 'p11'
FAR = .20
GAINS = tuple(g/100 for g in range(35,52,2))
COLORS = tuple(product(GAINS,repeat=3))


def response(rgb,z,setting):
    if setting==stride.REFERENCE:
        return NATIVE(rgb,z,setting)
    if len(setting)!=3 or not all(g in GAINS for g in setting):
        raise ValueError('unregistered sensor response')
    if rgb.shape!=(512,512,3) or rgb.dtype!=np.uint8 or z.shape!=(512,512) or z.dtype!=np.float32:
        raise ValueError('incorrect optical packet')
    if not np.isfinite(z).all() or z.min()<0. or not 0.<z.max()<.30:
        raise ValueError('invalid depth')
    out = np.empty_like(rgb)
    for i,g in enumerate(setting):
        lut = np.rint(g*np.arange(256)).astype(np.uint8).tobytes()
        out[:,:,i] = np.frombuffer(rgb[:,:,i].tobytes().translate(lut),np.uint8).reshape(512,512)
    return out,np.where(z<FAR,z,np.float32(0.))


if __name__=='__main__':
    with (patch.multiple(track,REFS=(stride.REFERENCE,),MODES=(PHASE,),MEASURE=COLORS,select=stride.aligned),
          patch.object(track.optics,'response',response)):
        track.main()
