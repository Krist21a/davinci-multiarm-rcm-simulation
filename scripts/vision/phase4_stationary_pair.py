"""Image-only stationarity checks for two already acquired WORK triplets."""
from decimal import Decimal
import math
import numpy as np

import phase4_camera_packet as packets


class Incompatible(ValueError):
    """Triplets cannot support the requested comparison."""


def combine(first,second):
    """Keep the optical inputs separate from registration and mechanical records."""
    rgb,a,valid = packets.packet('work',first)
    other,b,mask = packets.packet('work',second)
    if not np.array_equal(rgb,other):
        raise Incompatible('color')
    if not np.array_equal(valid,mask):
        raise Incompatible('validity')
    sample = valid[::8,::8]
    if sample.sum()<4096:
        raise Incompatible('support')
    dz = (a[::8,::8][sample].astype(float)-b[::8,::8][sample])*1000.
    mean,rms = float(np.mean(dz)),float(np.sqrt(np.mean(dz*dz)))
    nominal = math.sqrt(2.)*1000.*packets.SIGMA
    if abs(mean)>.02 or not .90*nominal<=rms<=1.10*nominal:
        raise Incompatible('depth')
    # Preserve sensor orientation, dtype and invalid zeros. No averaging across
    # masks, spatial neighbourhoods, previous poses or clean depth.
    depth = np.add(a,b,dtype=np.float32)
    depth *= np.float32(.5)
    return (rgb,depth,valid),dict(samples=len(dz),mean_mm=mean,rms_mm=rms)


def interval(distance_mm,radius_mm):
    """Diagnostic geometry only. No action, coverage estimate or release decision."""
    if (type(radius_mm) not in (float,int) or not math.isfinite(radius_mm) or radius_mm<0.
            or (distance_mm is not None and (type(distance_mm) not in (float,int)
                or not math.isfinite(distance_mm) or distance_mm<0.))):
        raise ValueError('invalid distance or radius')
    if distance_mm is None:
        return 'unresolved'
    distance,radius,limit = Decimal(str(distance_mm)),Decimal(str(radius_mm)),Decimal('0.05')
    if distance+radius<limit:
        return 'inside'
    if distance-radius>=limit:
        return 'outside'
    return 'unresolved'
