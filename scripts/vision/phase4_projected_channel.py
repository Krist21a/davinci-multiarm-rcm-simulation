"""Projected native-ray progress in the isolated REVIEW worker. No actuator interface."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_native_pixels as pixels
from phase4_plain_read import require,Unreadable
import phase4_narrow_channel as bridge


def observe(rgb,depth,valid,reference=None):
    """Use only the projected surface. Preserve the prior baseline and disagreement gates."""
    try:
        require(depth.shape==valid.shape==bridge.optics.SHAPE
                and rgb.shape==(*depth.shape,3) and rgb.dtype==np.uint8
                and valid.dtype==bool and depth.dtype==np.float32)
        base = None
        if reference is not None:
            require(reference['status']=='BASELINE' and reference['source']=='native-projected-v1')
            base = reference['measurement']
            require(base is not None)
        axis,regions = pixels.regions(rgb,depth,valid)
        current = pixels.measure(axis,regions,'projected')
        pair = pixels.progress(current,base)
        if base is None:
            return dict(status='BASELINE',source='native-projected-v1',measurement=current)
        require(pair is not None and len(pair)==2 and np.isfinite(pair).all())
        return dict(status='OBSERVED',measurement=current,bank_estimates_mm=pair,
                    progress_mm=sum(pair)*.5)
    except (Unreadable,KeyError,TypeError,AttributeError,np.linalg.LinAlgError):
        return dict(status='UNKNOWN')


@contextmanager
def channel(models=None,selection=None):
    # As in the preceding bridge, only startup selects the worker script. Inference has
    # access to read-only image arrays and optical history but no archive, seed or RPC.
    with patch.object(bridge,'__file__',__file__),bridge.channel(models,selection) as camera:
        yield camera


if __name__=='__main__':
    with patch.object(bridge.optics,'chord',sys.modules[__name__]):
        bridge.worker()
