"""Two disjoint axial measurements on one closed, unmarked third-stage blade."""
import numpy as np

import phase4_relative_cues as cues
from phase4_relative_cues import planar,window,require


def offset(group):
    # Both observations use the same face, so differencing removes that surface
    # and its reference range. The remaining term is flank minus distal metal.
    a = np.asarray(group['offset_mm'])
    c = np.asarray(group['cov_mm2'])
    delta = np.array([0.,1.,-1.])
    require(a.shape==(3,) and c.shape==(3,3) and np.isfinite(a).all() and
            np.isfinite(c).all() and np.allclose(c,c.T) and np.linalg.eigvalsh(c).min()>0.)
    return float(delta@a),float(np.sqrt(delta@c@delta))


def measure(packet,constants):
    require(len(packet)==3 and all(not x.flags.writeable for x in packet))
    image = cues.rim.observe(packet,constants)
    chart,mark = image['chart'],image['landmark']
    require(chart and chart['state']=='near' and image['jaw']=='closed' and mark and mark['prefix']==5)
    arrays = tuple(window.Window(x) for x in packet)
    axis = planar.datum(*arrays,36)
    blade = planar.distal(*arrays,axis)
    require(blade['jaw']=='closed' and blade['samples']>=220)
    point,n = cues.profile(*arrays,axis)
    tip = np.array(chart['tip_m'])
    v,u = np.array(chart['v']),np.array(chart['u'])
    projection = float(1000.*((point-tip)@v))
    return dict(tip=tip.tolist(),v=v.tolist(),projection_mm=projection,flank_samples=n,
                distal_samples=blade['samples'],hinge=cues.occlusion(*arrays,tip,u,v))


def axial(measured,bias,group):
    require(abs(bias)<=.15 and measured['distal_samples']>=220 and measured['flank_samples']>=220)
    distance,sigma = offset(group)
    residual = measured['projection_mm']-distance
    require(np.isfinite(residual) and sigma>0.)
    return dict(distal=float(-bias),flank=float(residual-bias),differential_mm=float(residual),
                scale_mm=sigma,consistent=bool(abs(residual)<=2.*sigma))
