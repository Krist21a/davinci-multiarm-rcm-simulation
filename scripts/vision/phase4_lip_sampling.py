"""Measure three more native depth patches close to the free lip of an uncut WORK image."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_bent_entry as bent
from phase4_bent_entry import arc,work,require


def levels(end):
    require(np.isfinite(end) and 60.<end<120.)
    initial = np.linspace(4.,end-6.,16)
    extra = (initial[-4:-1]+initial[-3:])*.5
    return np.sort(np.r_[initial,extra])


def section(inputs,ref,far,axes,half,geometry,cal):
    pixels,rim = bent.skin_pixels(inputs,ref)
    edge = pixels[-1]
    anchor = 1000.*far@axes.T
    u = geometry['lateral']
    centres = levels(float(np.polyval(edge,2.)))
    # Each fit can fail on its own. No interpolation of previous depth estimates.
    samples = [bent.point_at(pixels,ref,anchor,axes,u,d) for d in centres]
    strip = np.array([s[0] for s in samples])
    strip[:,1] += half+geometry['bias_mm']
    last = bent.lip(*pixels[:3],rim,edge,ref,far,axes,u)
    curve = np.vstack(([0.,0.],strip,last))
    v,h,length = bent.along_curve(curve,cal['arc_mm'])
    arc_mm = np.linalg.norm(np.diff(curve,axis=0),axis=1).cumsum()
    margin = float(arc_mm[-3]-cal['arc_mm'][0])
    require(margin>0.)
    return [u,v-.10,h],dict(arc_mm=length,curve_mm=curve.tolist(),levels_px=centres.tolist(),
                            margin_mm=margin,min_samples=min(s[2] for s in samples),
                            max_scatter_mm=max(s[3] for s in samples))


@contextmanager
def channel(offsets,fit):
    with patch.object(work,'__file__',__file__),work.channel(offsets,fit) as reader:
        yield reader


if __name__=='__main__':
    fixed = bent.calibration()
    with patch.object(arc.sensor,'boundary',arc.arc.boundary),patch.object(bent,'section',section), \
            patch.object(work,'observe',lambda inputs,constants:bent.observe(inputs,constants,fixed)):
        work.worker()
