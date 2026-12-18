"""Single-exposure slit range from the visible face/wall boundary in the native WORK crop."""
import math

import numpy as np

import phase4_work_window as window
from phase4_plain_read import datum, face, wall, require
from phase4_plain_work import lift
from phase4_optical_tip import distal


def boundary(skin, rim, width, along, c, s):
    """Use pixel interfaces on the exposed centre strip. Never bridge a missing wall."""
    edges = []
    for dy,dx,step,cross in ((-1,0,c,-s),(0,1,s,c)):
        near = np.roll(rim,(-dy,-dx),axis=(0,1))
        interior = skin & near & (abs(width-2.)<9.) & (along>10.) & (along<80.)
        interior[[0,-1],:] = False
        interior[:,[0,-1]] = False
        edges.extend(zip(width[interior]+.5*cross-2.,along[interior]+.5*step))
    require(len(edges)>=14)
    x,y = np.asarray(edges).T
    require(x.min()<-6. and x.max()>6. and np.max(np.diff(np.sort(x)))<=3.)
    H = np.column_stack((np.ones_like(x),x))
    p = np.linalg.lstsq(H,y,rcond=None)[0]
    residual = y-H@p
    require(abs(p[1])<.25 and max(abs(residual))<1.5 and np.std(residual)<.6)
    return float(p[0]),float(np.std(residual,ddof=2)/math.sqrt(len(y))),len(y)


def surface(rgb,z,valid,a):
    """Fit inverse depth on distinct native rays behind the boundary, not on mixed rim pixels."""
    c,s = math.cos(a.angle),math.sin(a.angle)
    x,y = np.meshgrid(round(a.x)+np.arange(-85,86),round(a.y)+np.arange(-100,45))
    width = c*(x-a.x)+s*(y-a.y)
    along = s*(x-a.x)-c*(y-a.y)
    color = rgb[y,x]
    skin = face(color)
    level,uncertainty,count = boundary(skin,wall(color),width,along,c,s)
    strip = (abs(width-2.)<=48.) & (along>=level-32.) & (along<=level-2.) & (along>=2.)
    obs = z[y,x]
    keep = strip & skin & valid[y,x] & np.isfinite(obs)
    require(keep.sum()>=1200 and keep.sum()>=.85*strip.sum()
            and all((keep & ((width-2.)*sign>0.)).sum()>=500 for sign in (-1,1)))
    H = np.stack([np.ones_like(width),width-2.,along-level],-1)[keep]
    values = obs[keep].astype(float)
    require(values.min()>.10 and values.max()<.17)
    params = np.linalg.lstsq(H,1./values,rcond=None)[0]
    depth = 1./params[0]
    residual = np.std(values-1./(H@params),ddof=3)
    slope = -params[2]*depth**2
    require(.10<depth<.17 and -.00025<slope<-.00005 and residual<.00085)
    # The standard error measures within-frame scatter, not a bound on model bias.
    variance = residual**2*np.linalg.inv(H.T@H)[0,0]+(slope*uncertainty)**2
    pixel = (a.x+c*2+s*level,a.y+s*2-c*level)
    return np.array(lift(*pixel,depth)),dict(level_px=level,edges=count,rays=int(len(values)),
        scatter_mm=float(residual*1000),sigma_mm=float(1000*math.sqrt(variance)))


def observe(inputs,constants):
    """Only current RGB-D, validity and fixed optical calibration. No state from other frames."""
    require(len(inputs)==3 and all(not im.flags.writeable for im in inputs))
    arrays = tuple(window.Window(im) for im in inputs)
    work = window.work
    offsets,fit = work.calibration(constants)
    a = datum(*arrays,36)
    # The metal depth is read independently of the material plane and the slit depth.
    blade = distal(*arrays,a)
    require(blade['jaw']=='closed')
    face_point,evidence = surface(*arrays,a)
    chart = work.chart.calibrated(*arrays,offsets,fit)
    state,basis = work.chart.coordinates(chart) if chart['observed'] else (None,None)
    require(state=='near' and chart['state']==state)
    mark = work.chart.landmark(chart)
    require(mark is not None and mark['prefix']==7 and .70<mark['pitch_mm']<1.10)
    tip = np.add(blade['blade_m'],offsets['closed'])+.001*basis@fit[state]['tip_mm']
    require(np.allclose(tip,chart['tip_m'],atol=1.e-12,rtol=0.))
    # Convert the observed surface to its neutral plane using measured rim thickness.
    # Only the longitudinal coordinate is replaced. Preserve the calibrated transverse datum.
    mid = face_point+.001*chart['half_mm']*basis[:,2]
    raw = np.add(chart['front_m'],chart['correction_m'])
    v = basis[:,1]
    offset = float((mid-raw)@v)
    require(np.linalg.norm(mid-raw)<=.0004 and abs(offset)<=.0004)
    return dict(evidence,patch_m=face_point.tolist(),neutral_m=mid.tolist(),
                tip_m=tip.tolist(),front_m=(raw+offset*v).tolist(),raw_m=raw.tolist(),
                delta_mm=1000.*offset,blade_samples=blade['samples'])
