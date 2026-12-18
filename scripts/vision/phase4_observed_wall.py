"""Compare a face chord with the visible front projected onto the measured wall plane."""
import numpy as np

from phase4_relative_cues import unit,rim,window,lift,require,planar


def points(x,y,z):
    return np.column_stack(((959.5-x)*z/window.FOCAL,(719.5-y)*z/window.FOCAL,z))


def project(ray,axis,observed):
    """Point on the camera ray through the lip, constrained by actual wall samples."""
    require(ray.shape==axis.shape==(3,) and observed.ndim==2 and observed.shape[1]==3
            and len(observed)>=24 and np.isfinite(observed).all() and np.isfinite(ray).all()
            and abs(np.linalg.norm(axis)-1.)<1.e-6 and abs(ray@axis)>.5)
    distances = observed@axis
    depth = float(np.mean(distances)/(ray@axis))
    require(.10<depth<.17 and np.std(distances)<.0012)
    return depth*ray


def measure(packet,constants):
    require(len(packet)==3 and all(not x.flags.writeable for x in packet))
    image = rim.observe(packet,constants)
    chart,mark = image['chart'],image['landmark']
    require(chart and chart['state']=='near' and image['jaw']=='closed' and mark and mark['prefix']==5)
    rgb,z,valid = (window.Window(x) for x in packet)
    a = planar.datum(rgb,z,valid,36)
    c,s = np.cos(a.angle),np.sin(a.angle)
    y,x = np.mgrid[round(a.y)-100:round(a.y)+45,round(a.x)-85:round(a.x)+86]
    width = c*(x-a.x)+s*(y-a.y)
    along = s*(x-a.x)-c*(y-a.y)
    skin,wall = planar.face(rgb[y,x]),planar.wall(rgb[y,x])
    level,uncertainty,edges = planar.boundary(skin,wall,width,along,c,s)
    # Do not treat the centre of a partly hidden wall as the centre of its visible samples.
    mask = wall & (abs(width-2.)<8.) & (along>level) & (along<level+18.)
    good = mask & valid[y,x] & np.isfinite(z[y,x])
    require(good.sum()>=24 and good.sum()>=.85*mask.sum() and
            all((good & ((width-2.)*sign>0.)).sum()>=8 for sign in (-1,1)))
    xx,yy = x[good],y[good]
    values = z[yy,xx].astype(float)
    require(values.min()>.10 and values.max()<.17 and np.std(values)<.0012)
    actual = points(xx,yy,values)
    u,v = np.array(chart['u']),np.array(chart['v'])
    ray = np.array(lift(a.x+c*2.+s*level,a.y+s*2.-c*level,1.))
    back = np.array(lift(a.x+c*2.,a.y+s*2.,a.depth))
    near = project(ray,v,actual)
    diff = back-near
    direction = unit(diff-u*(diff@u))
    require(.0025<direction@diff<.0125 and abs(diff@u)<.0004)
    # Equal half-thickness shifts at both ends cancel. Check the wall position independently.
    normal = unit(np.cross(u,v))
    far = back+.001*chart['half_mm']*normal
    inside = near+.001*chart['half_mm']*normal
    require(np.linalg.norm(inside-chart['front_m'])<=.0004)
    require(np.linalg.norm((far-inside)-diff)<1.e-10)
    return dict(heading=direction.tolist(),original=v.tolist(),u=u.tolist(),rays=int(len(actual)),
                edges=edges,interface_px=level,uncertainty_px=uncertainty,
                sampled_px=float(along[good].mean()-level),assumed_px=chart['half_mm']*a.scale)
