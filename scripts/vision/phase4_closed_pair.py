"""Calibrate the metal and the material independently in the same closed exposure."""
import numpy as np

import phase4_curved_surface as surface
from phase4_curved_surface import require


def correct(o,measurement,bias,origin):
    """Use two constant signed optical biases. Encoder position can veto, never set either point."""
    require(type(bias) is float and abs(bias)<=.15 and o['prefix']==7
            and measurement['digest']==o['digest'] and 'error' not in measurement)
    delta = measurement['delta_mm']
    require(type(delta) is float and abs(delta)<=.4 and abs(np.linalg.norm(o['v'])-1.)<1.e-6)
    tip = o['tip']-.001*bias*o['v']
    front = o['front']+.001*delta*o['v']
    require(np.isfinite((front,tip,origin)).all() and np.linalg.norm(tip-origin)<=.0004)
    return dict(o,tip=tip,front=front)
