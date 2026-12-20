"""Estimate the inner face from the visible rim with preterminal wall measurements only."""
from types import FunctionType,SimpleNamespace

import numpy as np

import phase4_bank_projection as projection
from phase4_plain_read import require

# Central wall extent in native wide pixels on the eleven usable nonterminal pairs.
THICKNESS = (3.834115047974467,3.789288244116432,3.834119027332017,3.7446136916782446,3.7894404955362786)
QUARTILES = (3.54793513069822,3.8343852463736416)
FIELD = (.70,.20,'p00','fixed_face')
BASE = (.85,.20,'p00','fixed_face')
MODES = ('rim','paired')


def route(banks):
    """Before inference. The two apparent thicknesses must depart in the same direction."""
    projection.bank.extent(banks,projection.CAL['gradient'])
    w = [v['rim_px']-v['lip_px'] for v in banks]
    return max(w)<QUARTILES[0] or min(w)>QUARTILES[1]


def measure(banks,cal):
    """Retain the native inner face for the detector and use the outer rim as a second ruler."""
    require(cal==projection.CAL)
    original = projection.bank.measure(banks,cal)
    def estimate(width,fit):
        values = [dict(b,lip_px=b['rim_px']-width) for b in banks]
        require(all(abs(a['lip_px']-b['lip_px'])<=1. for a,b in zip(banks,values,strict=True)))
        adjusted = dict(cal,fit=fit,folds=[fit]*4)
        value = projection.bank.measure(values,adjusted)
        require(all(abs(a-b)<=.45 for a,b in zip(original['banks_mm'],value['banks_mm'],strict=True)))
        return value
    main,*others = [estimate(width,fit) for width,fit in zip(THICKNESS,[cal['fit'],*cal['folds']],strict=True)]
    folds = [v['mm'] for v in others]
    return dict(main,fold_mm=folds,spread_mm=max(abs(v-main['mm']) for v in folds))


# The executable aperture, scale, displacement, uncertainty and overlap tests are unchanged.
def bind(fn,**updates):
    return FunctionType(fn.__code__,dict(fn.__globals__,**updates),fn.__name__,fn.__defaults__,fn.__closure__)


verify = bind(projection.verify,bank=SimpleNamespace(measure=measure))
