"""Passive report of geometry-only endpoint choices for reference replay."""
import sys
from unittest.mock import patch

import numpy as np

import phase4_entry_raster_worker as optical
from phase4_entry_raster_worker import Inward,forward_pixel,transport


class Trace(Inward):
    def decide(self,obj,rgb,z):
        if obj.get('state')!='READ' or obj.get('reference') is not True:
            return super().decide(obj,rgb,z)
        rows = []
        def sample(points):
            pixel = forward_pixel(points)
            rows.append(dict(line=np.asarray(points[:3]).tolist(),chosen=pixel.tolist()))
            return pixel
        with patch.object(optical,'forward_pixel',sample):
            reply = super().decide(obj,rgb,z)
        return dict(reply,endpoint=rows)


if __name__=='__main__':
    with patch.object(transport.frozen,'Adapter',Trace):
        transport.main(sys.argv[1])
