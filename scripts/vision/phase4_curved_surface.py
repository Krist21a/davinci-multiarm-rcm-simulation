"""Bounded longitudinal bending model for the material face in one WORK exposure."""
import numpy as np

import phase4_current_surface as planar
from phase4_current_surface import boundary,face,wall,lift,require,window


def curve(width,along,depth):
    """Local second-order inverse-depth expansion along the slit, linear across its banks."""
    require(width.shape==along.shape==depth.shape and depth.ndim==1 and len(depth)>=1200
            and np.isfinite((width,along,depth)).all() and depth.min()>.10 and depth.max()<.17)
    H = np.column_stack((np.ones_like(width),width,along,along*along))
    fit,_,rank,_ = np.linalg.lstsq(H,1./depth,rcond=None)
    require(rank==4 and fit[0]>0 and (H@fit>0.).all())
    z = 1./fit[0]
    residual = np.std(depth-1./(H@fit),ddof=4)
    gradient = -(fit[2]+2.*fit[3]*np.array([0.,along.min()]))*z**2
    require(.10<z<.17 and min(gradient)>-.00025 and max(gradient)<-.00005 and residual<.00085)
    return z,float(gradient[0]),float(residual),np.linalg.inv(H.T@H)[0,0]


def surface(rgb,z,valid,a):
    c,s = np.cos(a.angle),np.sin(a.angle)
    x,y = np.meshgrid(round(a.x)+np.arange(-85,86),round(a.y)+np.arange(-100,45))
    width = c*(x-a.x)+s*(y-a.y)
    along = s*(x-a.x)-c*(y-a.y)
    color = rgb[y,x]
    skin = face(color)
    level,uncertainty,count = boundary(skin,wall(color),width,along,c,s)
    strip = (abs(width-2.)<=48.) & (along>=2.) & (along<=level-2.)
    obs = z[y,x]
    keep = strip & skin & valid[y,x] & np.isfinite(obs)
    require(keep.sum()>=1200 and keep.sum()>=.85*strip.sum()
            and all((keep & ((width-2.)*sign>0.)).sum()>=500 for sign in (-1,1)))
    depth,slope,residual,leverage = curve(width[keep]-2.,along[keep]-level,obs[keep].astype(float))
    variance = residual**2*leverage+(slope*uncertainty)**2
    px = (a.x+c*2+s*level,a.y+s*2-c*level)
    return np.array(lift(*px,depth)),dict(level_px=level,edges=count,rays=int(keep.sum()),
        scatter_mm=float(residual*1000),sigma_mm=float(1000*np.sqrt(variance)))


def observe(inputs,constants,bias):
    """Only current RGB-D, validity and fixed optical calibration. No state from other frames."""
    require(type(bias) is float and np.isfinite(bias) and abs(bias)<=.15)
    require(len(inputs)==3 and all(not im.flags.writeable for im in inputs))
    arrays = tuple(window.Window(im) for im in inputs)
    work = window.work
    offsets,fit = work.calibration(constants)
    a = planar.datum(*arrays,36)
    # The metal depth is read independently of the material plane and the slit depth.
    blade = planar.distal(*arrays,a)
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
    offset = float((mid-raw)@v)-.001*bias
    require(np.linalg.norm(mid-raw)<=.0004 and abs(offset)<=.0004)
    return dict(evidence,patch_m=face_point.tolist(),neutral_m=mid.tolist(),
                tip_m=tip.tolist(),front_m=(raw+offset*v).tolist(),raw_m=raw.tolist(),
                delta_mm=1000.*offset,bias_mm=bias,blade_samples=blade['samples'])
