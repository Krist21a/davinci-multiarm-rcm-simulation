"""Same-shutter entrance with a verified metal occlusion on the unprinted simulation stock."""
import math
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_open_station as station
from phase4_open_station import work,window,check
import phase4_wall_fit as wall
import phase4_closed_surface as chart


def metal(rgb):
    r,g,b = rgb.astype(np.int16).transpose(2,0,1)
    return (b>r+5)&(g>r-5)&(b>g+4)&(g>42)&(g<245)


def edge_fit(u,edge,width,skin,occluded):
    visible = (width>=8)&(width<=18)&(edge>=85)&(edge<=110)
    hidden = np.flatnonzero(~visible)
    check(np.array_equal(u,np.arange(-44,45)) and 10<=len(hidden)<=32
          and np.all(np.diff(hidden)==1) and u[hidden[0]]>=-31 and u[hidden[-1]]<=-2
          and visible[abs(u)<=1].all())
    curve = np.polyval(np.polyfit(u[visible],edge[visible],2),u)
    check(np.max(abs(edge[visible]-curve[visible]))<=3. and np.max(abs(np.diff(curve)))<.5)
    level = float(np.median(edge[abs(u)<=1]))
    check(abs(level-curve[44])<=2.)
    # Every pixel in the inner strip must be stock or the identified blade.
    i = 155-np.where(visible,edge,np.rint(curve)).astype(int)+np.arange(4,11)[:,None]
    check((skin|occluded)[i,np.arange(len(u))].all()
          and occluded[i[:,hidden],hidden].mean()>=.80)
    return visible,level


def front_fit(rgb,z,valid,ref):
    u,d = np.meshgrid(np.arange(-44,45),np.arange(155,-1,-1))
    x,y = ref.pixels(u+2,d)
    pixels = rgb[y,x]
    skin,rim = chart.face(pixels),wall.wall(pixels)
    edge = 155-skin.argmax(0)
    width = 155-(skin|rim).argmax(0)-edge
    visible,level = edge_fit(u[0],edge,width,skin,metal(pixels))
    span = float(np.median(width[visible]))
    inside = visible & rim & (d>=edge+2) & (d<edge+width-1)
    good = inside & valid[y,x] & np.isfinite(z[y,x])
    means = []
    for selection in (u<=-32,u>=32,(u>=-1)&(u<=8)):
        pick = selection & good
        check(pick.sum()>=.85*(selection & inside).sum())
        rays = np.unique(y[pick]*1920+x[pick])
        vals = z[rays//1920,rays%1920].astype(float)
        check(len(vals)>=48 and np.unique(u[pick]).size>=5 and vals.std()<.0012 and .10<vals.mean()<.16)
        means.append(float(vals.mean()))
    check(np.ptp(means)<=.00035)
    _,idx = np.unique(y[good]*1920+x[good],return_index=True)
    # Fit depth vs position within the actual rim, allowing its projected edge to curve.
    du = u[good][idx].astype(float)
    dy = (d-edge-.5*width)[good][idx]
    design = np.column_stack((np.ones_like(du),du,dy))
    values = z[y[good][idx],x[good][idx]].astype(float)
    fit,_,rank,_ = np.linalg.lstsq(design,values,rcond=None)
    scatter = float((values-design@fit).std())
    check(rank==3 and scatter<.0012 and .10<fit[0]<.16 and max(abs(means-fit[0]))<=.00035)
    point = chart.ray(ref,[2.,level+.5*span])*fit[0]
    return dict(front_m=point.tolist()),dict(samples=len(idx),scatter_mm=scatter*1000.,
            side_depth_m=means,hidden_columns=int((~visible).sum()),level_px=level,span_px=span)


def visible_surface(inputs,ref,far,axes,lateral,along,half):
    rgb,z,valid = inputs
    y0,x0 = int(ref.y),int(ref.x)
    yy,xx = np.ogrid[y0-220:y0+80,x0-100:x0+190]
    c,s = math.cos(ref.angle),math.sin(ref.angle)
    u = c*(xx-ref.x)+s*(yy-ref.y)
    d = s*(xx-ref.x)-c*(yy-ref.y)
    i,j = np.nonzero((abs(u)<75.) & (d>5.) & (d<139.))
    y,x = yy[i,0],xx[0,j]
    rays = np.column_stack([(959.5-x)/chart.FOCAL,(719.5-y)/chart.FOCAL,np.ones(len(x))])@axes.T
    check(len(rays)>1000 and rays[:,2].min()>.15)
    anchor = 1000.*far@axes.T
    pixels = rgb[y,x][None,:,:]
    skin,blade = chart.face(pixels)[0],metal(pixels)[0]
    noisy = z[y,x].astype(float)*1000.
    good = valid[y,x] & np.isfinite(noisy)
    height = -half
    for _ in range(3):
        plane = (anchor[2]+height)/rays[:,2]
        du = plane*rays[:,0]-anchor[0]-lateral
        dv = plane*rays[:,1]-anchor[1]-along
        patch = (abs(du)<2.) & (abs(dv)<.90)
        k = good & skin & patch
        masked = blade & patch
        check(200<=masked.sum()<=600 and good[masked].all() and (skin|blade)[patch].all()
              and k.sum()>=800 and k.sum()>=.9*(patch & ~blade).sum()
              and min((k & (du*side>0.)).sum() for side in (-1,1))>=250
              and np.ptp(du[k])>3.5 and np.ptp(dv[k])>1.5)
        h = np.column_stack([np.ones(k.sum()),du[k],dv[k]])
        measured = (noisy[k]-plane[k])*rays[k,2]
        coeff,_,rank,_ = np.linalg.lstsq(h,measured,rcond=None)
        check(rank==3 and np.std(h@coeff-measured)<.30 and np.linalg.norm(coeff[1:])<.25)
        height += coeff[0]
    check(abs(coeff[0])<.025 and abs(height+half)<.45)
    return float(height+half),int(k.sum()),int(masked.sum())


def measure(inputs,constants,geometry,calibrated):
    result = station.measure(inputs,constants,geometry,calibrated)
    result.update(entrance=None,failed_at='blade')
    if not result.get('observed') or not result['profiles']['station']['valid']:
        return result
    views = tuple(window.Window(a) for a in inputs)
    try:
        result['failed_at'] = 'datum'
        ref = chart.datum(*views,36)
        far,axes,half,error = chart.reference_frame(views,ref,geometry['rim'],geometry['bearing'])
        check(np.linalg.norm(far-result['edge_m'])<1.e-9)
        result['failed_at'] = 'wall'
        front,quality = front_fit(*views,ref)
        length = float((far-front['front_m'])@axes[1])*1000.
        result['failed_at'] = 'length'
        check(10.5<length<12.)
        result['failed_at'] = 'surface'
        lateral = geometry['lateral']
        along = float(chart.design(0)@geometry['along'])
        check(abs(lateral)<.15 and -10.<along<-3. and abs(geometry['bias_mm'])<.05)
        normal,count,shadow = visible_surface(views,ref,far,axes,lateral,along,half)
        local = [lateral,along-chart.DISTANCE,normal+geometry['bias_mm']]
        point = far+.001*(np.asarray(local)@axes)
        result.update(failed_at=None,entrance=dict(uncut_hypothesis=True,front_m=front['front_m'],
            axes=axes.tolist(),depth_check_mm=error,half_mm=half,local_mm=local,samples=count,
            shadow=shadow,wall=quality,point_m=point.tolist(),length_mm=length))
    except (ValueError,KeyError,IndexError,TypeError,ArithmeticError,np.linalg.LinAlgError):
        pass
    return result


@contextmanager
def channel(constants):
    with patch.multiple(work,__file__=__file__,SHAPE=window.SHAPE),work.channel(*constants) as reader:
        yield reader


if __name__=='__main__':
    fixed = station.base.model.calibration()
    calibrated = station.calibration()
    with patch.multiple(work,SHAPE=window.SHAPE,observe=lambda images,c:measure(images,c,fixed,calibrated)):
        work.worker()
