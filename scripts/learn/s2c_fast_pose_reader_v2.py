"""Padded Region-of-Interest variant of the frozen fast pose reader."""
from types import FunctionType

import s2u3a1_fast_pose_reader as fast

_frozen_roi_window = fast.roi_window


def roi_window(origin,tile,size):
    frozen = _frozen_roi_window(origin,tile,size)
    if size!=512:
        return frozen
    x,y = (int(v) for v in origin)
    return (max(0,x-64),max(0,y-64),min(512,x+tile+64),min(512,y+tile+64))


def _bind_with_roi(fn):
    scope = dict(fn.__globals__)
    scope['roi_window'] = roi_window
    clone = FunctionType(fn.__code__,scope,fn.__name__,fn.__defaults__,fn.__closure__)
    clone.__kwdefaults__ = dict(fn.__kwdefaults__ or {})
    return clone


class Reader(fast.Reader):
    estimate_roi = _bind_with_roi(fast.Reader.estimate_roi)


render_roi = fast.render_roi
articulated = fast.articulated
