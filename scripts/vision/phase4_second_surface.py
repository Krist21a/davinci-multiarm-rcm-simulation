"""Read the blade and both material ranges in a single closed second-stroke exposure."""
import numpy as np

import phase4_curved_surface as curved
from phase4_curved_surface import planar,window,require


def observe(inputs,constants):
    """Camera coordinates only. The worker never sees the robot pose or the stage index."""
    require(len(inputs)==3 and all(not im.flags.writeable for im in inputs))
    arrays = tuple(window.Window(im) for im in inputs)
    work = window.work
    offsets,fit = work.calibration(constants)
    chart = work.chart.calibrated(*arrays,offsets,fit)
    state,basis = work.chart.coordinates(chart) if chart['observed'] else (None,None)
    require(state=='near' and chart['state']==state)
    mark = work.chart.landmark(chart)
    require(mark is not None and mark['prefix']==3 and not mark['cross_checked']
            and .70<mark['pitch_mm']<1.10)
    a = planar.datum(*arrays,36)
    blade = planar.distal(*arrays,a)
    require(blade['jaw']=='closed')
    tip = np.add(blade['blade_m'],offsets['closed'])+.001*basis@fit[state]['tip_mm']
    require(np.allclose(tip,chart['tip_m'],atol=1.e-12,rtol=0.))
    face,details = curved.surface(*arrays,a)
    mid = face+.001*chart['half_mm']*basis[:,2]
    raw = np.add(chart['front_m'],chart['correction_m'])
    require(np.linalg.norm(mid-raw)<=.0004)
    return dict(details,neutral_m=mid.tolist(),tip_m=tip.tolist(),raw_m=raw.tolist(),
                difference_mm=float(1000.*((mid-raw)@basis[:,1])),blade_samples=blade['samples'])
