"""Single-shutter wall depth controls at the closed final slit. No previous image or pose."""
import numpy as np

from phase4_observed_wall import planar,window,points,require


def strip(width,along,level,wall,depth,valid,x,y,axis,centre,half):
    """Project distinct camera rays on the measured longitudinal axis. Reject one-sided data."""
    band = wall & (abs(width-2.)<half) & (along>level) & (along<level+18.)
    good = band & valid & np.isfinite(depth)
    require(half in (8,12) and good.sum()>=24 and good.sum()>=.85*band.sum()
            and all((good & ((width-2.)*sign>0.)).sum()>=8 for sign in (-1,1)))
    z = depth[good].astype(float)
    require(.10<z.min() and z.max()<.17 and abs(np.linalg.norm(axis)-1.)<1.e-6)
    axial = 1000.*((points(x[good],y[good],z)-centre)@axis)
    scatter = float(np.std(axial,ddof=1))
    require(scatter<1.2)
    left,right = [axial[(width[good]-2.)*sign>0.] for sign in (-1,1)]
    return dict(rays=len(z),left=len(left),right=len(right),scatter_mm=scatter,
                sigma_mm=float(scatter/np.sqrt(len(z))),offset_mm=float(axial.mean()),
                difference_mm=float(right.mean()-left.mean()))


def measure(inputs,chart):
    require(len(inputs)==3 and all(not a.flags.writeable for a in inputs)
            and chart and chart['observed'] and chart['state']=='near')
    rgb,z,valid = (window.Window(a) for a in inputs)
    a = planar.datum(rgb,z,valid,36)
    c,s = np.cos(a.angle),np.sin(a.angle)
    y,x = np.mgrid[round(a.y)-100:round(a.y)+45,round(a.x)-85:round(a.x)+86]
    width = c*(x-a.x)+s*(y-a.y)
    along = s*(x-a.x)-c*(y-a.y)
    color = rgb[y,x]
    wall = planar.wall(color)
    level,_,edges = planar.boundary(planar.face(color),wall,width,along,c,s)
    axis,centre = np.array(chart['v']),np.array(chart['front_m'])
    result = [strip(width,along,level,wall,z[y,x],valid[y,x],x,y,axis,centre,h) for h in (8,12)]
    require(result[1]['rays']>result[0]['rays'])
    return dict(edges=edges,level_px=level,core=result[0],wide=result[1])


def changes(item):
    """Compare absolute projection to the differential estimate at the old optical datum."""
    a,b = item['core'],item['wide']
    require(item['edges']>=14 and b['rays']>a['rays']>=24 and all(
        min(v['left'],v['right'])>=8 and v['left']+v['right']<=v['rays']
        and 0.<=v['scatter_mm']<1.2 and abs(v['offset_mm'])<=.4
        and abs(v['sigma_mm']-v['scatter_mm']/np.sqrt(v['rays']))<1.e-9 for v in (a,b)))
    return dict(core=a['offset_mm'],wide=b['offset_mm'],difference=b['offset_mm']-a['offset_mm'])
