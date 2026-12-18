"""Current-frame optical range comparison on disjoint strips. No motion or hidden geometry."""
import numpy as np

import phase4_curved_surface as face
from phase4_curved_surface import require

MODES = ('current','wide','split')


def combine(core,outer):
    """One shared colour edge, two non-overlapping sets of depth rays."""
    a,b = core,outer
    errors = np.array([p['noise'] for p in (a,b)])
    require(np.isfinite(errors).all() and errors.min()>0 and a['edge']==b['edge'])
    weights = errors**-2
    weights /= weights.sum()
    depth = float(weights@[a['depth'],b['depth']])
    slope = float(weights@[a['slope'],b['slope']])
    noise = float(np.linalg.norm(weights*errors))
    spread = abs(a['depth']-b['depth'])
    standard = np.hypot(np.linalg.norm(errors),(a['slope']-b['slope'])*a['edge'])
    return dict(depth=depth,sigma=float(np.hypot(noise,slope*a['edge'])),
                difference_mm=1000.*spread,z=float(spread/standard),
                weight=float(weights[0]),rays=a['rays']+b['rays'])


def bands(inputs,axis):
    rgb,z,valid = inputs
    c,s = np.cos(axis.angle),np.sin(axis.angle)
    x,y = np.meshgrid(round(axis.x)+np.arange(-85,86),round(axis.y)+np.arange(-100,45))
    w = c*(x-axis.x)+s*(y-axis.y)
    t = s*(x-axis.x)-c*(y-axis.y)
    color = rgb[y,x]
    skin = face.face(color)
    level,edge,count = face.boundary(skin,face.wall(color),w,t,c,s)
    obs = z[y,x]
    visible = skin & valid[y,x] & np.isfinite(obs)
    span = (t>=2.) & (t<=level-2.)
    w = w-2.
    def fit(region):
        strip = region & span
        keep = strip & visible
        require(keep.sum()>=1200 and keep.sum()>=.85*strip.sum() and
                all((keep & (w*sign>0.)).sum()>=500 for sign in (-1,1)))
        depth,slope,residual,leverage = face.curve(w[keep],t[keep]-level,obs[keep].astype(float))
        noise = float(residual*np.sqrt(leverage))
        return dict(depth=float(depth),sigma=float(np.hypot(noise,slope*edge)),
                    slope=slope,noise=noise,rays=int(keep.sum()),edge=edge)
    core = fit(abs(w)<=48.)
    tag = dict(current=core)
    try:
        tag['wide'] = fit(abs(w)<=80.)
    except (ValueError,np.linalg.LinAlgError):
        pass
    try:
        outer = fit((abs(w)>48.) & (abs(w)<=80.))
        tag['split'] = combine(core,outer)
    except (ValueError,np.linalg.LinAlgError):
        pass
    point = (axis.x+c*2+s*level,axis.y+s*2-c*level)
    return point,count,tag


def alternatives(inputs,constants,bias):
    original = face.observe(inputs,constants,bias)
    pixels = tuple(face.window.Window(a) for a in inputs)
    axis = face.planar.datum(*pixels,36)
    offsets,fit = face.window.work.calibration(constants)
    chart = face.window.work.chart.calibrated(*pixels,offsets,fit)
    state,basis = face.window.work.chart.coordinates(chart)
    require(state=='near')
    point,count,models = bands(pixels,axis)
    require(original['edges']==count and original['rays']==models['current']['rays']
            and abs(original['sigma_mm']-1000.*models['current']['sigma'])<1.e-9)
    choices = {}
    for name,v in models.items():
        patch = np.array(face.lift(*point,v['depth']))
        neutral = patch+.001*chart['half_mm']*basis[:,2]
        raw = np.array(original['raw_m'])
        delta = float(1000.*((neutral-raw)@basis[:,1])-bias)
        if abs(delta)>.40 or np.linalg.norm(neutral-raw)>.0004:
            continue
        choices[name] = dict(delta_mm=delta,sigma_mm=float(v['sigma']*1000.),rays=v['rays'])
        if name=='split':
            choices[name].update({k:v[k] for k in ('difference_mm','z','weight')})
    require('current' in choices and abs(choices['current']['delta_mm']-original['delta_mm'])<1.e-8)
    return dict(original,bands=choices)
