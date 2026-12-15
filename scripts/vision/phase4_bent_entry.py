"""Single-exposure diagnostic for the centreline of an intact, unprinted sheet."""
from contextlib import contextmanager
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import phase4_closed_arc_channel as arc
import phase4_optical_tip_v2 as tip
from phase4_plain_read import face,wall,require
from phase4_closed_surface import datum,reference_frame,ray,FOCAL

work = arc.work
CAL = Path(__file__).resolve().parents[2]/'validation/task/phase4_bent_entry_v1/calibration.json'
PIN = '9deb99ba8ee4100cad805783c184669ef20bcdb25c92fe6a9cc10da0f0980d65'


def calibration():
    raw = CAL.read_bytes()
    require(sha256(raw).hexdigest()==PIN)
    return json.loads(raw),arc.previous.calibration(),arc.calibration()


def fixed_rim(far,axes,centres):
    """Use the current fitted line. The leftmost visible pixel can move along it."""
    delta = 1000.*(np.asarray(centres)-far)@axes.T
    require(delta.shape==(2,3) and np.isfinite(delta).all())
    aligned = (abs(delta[:,0])<.10) & (np.linalg.norm(delta[:,1:],axis=1)<.025)
    require(aligned.sum()==1)
    shift = float(delta[aligned,0][0])
    return far+.001*shift*axes[0],shift


def skin_pixels(inputs,ref):
    """Obtain native, unrepeated skin rays. Measure the lip separately from the blade."""
    rgb,z,valid = inputs
    x0,y0 = int(ref.x),int(ref.y)
    require(220<=y0<=z.shape[0]-80 and 100<=x0<=z.shape[1]-190)
    yy,xx = np.ogrid[y0-220:y0+80,x0-100:x0+190]
    c,s = math.cos(ref.angle),math.sin(ref.angle)
    lateral = c*(xx-ref.x)+s*(yy-ref.y)
    inward = s*(xx-ref.x)-c*(yy-ref.y)
    i,j = np.nonzero((abs(lateral)<52.) & (inward>.5) & (inward<145.))
    y,x = yy[i,0],xx[0,j]
    a,d = lateral[i,j],inward[i,j]
    colours = rgb[y,x][None,:,:]
    depth = z[y,x].astype(float)*1000.
    live = valid[y,x] & (100.<depth) & (depth<170.)
    skin,rim = face(colours)[0],wall(colours)[0]
    # Fit the physical interface, not the outer wall silhouette.
    cols = np.arange(-32,34,2)
    index = np.floor((a+33.)/2.).astype(int)
    inside = (index>=0) & (index<len(cols))
    boundary = np.zeros(len(cols))
    visible = inside & skin & live
    np.maximum.at(boundary,index[visible],d[visible])
    require(np.all((boundary>60.) & (boundary<120.)))
    behind = inside & rim & live
    wall_count = np.bincount(index[behind],minlength=len(cols))
    require(np.all(wall_count>=12) and np.ptp(boundary)<20.)
    coeff = np.polyfit(cols,boundary+.5,2)
    require(np.std(np.polyval(coeff,cols)-boundary)<1.0)
    band = (abs(a)<30.) & (d<np.polyval(coeff,a)-2.)
    require(band.sum()>=3200 and (live & skin)[band].mean()>=.98)
    return (a,d,depth,skin & live,coeff),rim & live


def lip(a,d,depth,rim,edge,ref,far,axes,u):
    # Project the native wall, independently of the fitted skin tangent.
    index = np.floor((a+33.)/2.).astype(int)
    keep = (index>=0) & (index<33) & rim
    require(keep.sum()>=530)
    cols = np.arange(-32,34,2)
    outer = np.zeros(len(cols))
    np.maximum.at(outer,index[keep],d[keep])
    width = outer+.5-np.polyval(edge,cols)
    require(np.all((width>7.) & (width<18.)) and np.std(width)<1.25)
    centre = np.polyfit(cols,outer+.5-.5*width,2)
    x = a[keep]/32.
    y = (d[keep]-np.polyval(centre,a[keep]))/6.
    basis = np.column_stack([np.ones(len(x)),x,x*x,y,x*y])
    fit,_,rank,_ = np.linalg.lstsq(basis,depth[keep],rcond=None)
    require(rank==5 and np.std(basis@fit-depth[keep])<.85)
    lateral = 2.
    for _ in range(4):
        along = float(np.polyval(centre,lateral))
        z = float(np.polyval(fit[2::-1],lateral/32.))
        pos = (z*ray(ref,[lateral,along])-1000.*far)@axes.T
        lateral += (u-pos[0])*FOCAL/z
        require(100.<z<170. and abs(lateral)<16.)
    require(abs(pos[0]-u)<.001)
    return pos[1:]


def point_at(pixels,ref,anchor,axes,u,level):
    """Fit range on native camera rays before projecting onto material coordinates."""
    a,d,depth,visible,edge = pixels
    r = ray(ref,(0.,level))@axes.T
    slope = (ray(ref,(1.,level))-ray(ref,(0.,level)))@axes.T
    require(abs(slope[0])>.8/FOCAL)
    def offset(z):
        return ((anchor[0]+u)/z-r[0])/slope[0]
    centre = offset(ref.depth*1000.-level*.11)
    dx,dy = (a-centre)/38.,(d-level)/8.
    patch = (abs(dx)<1.) & (abs(dy)<1.) & (d<np.polyval(edge,a)-1.)
    keep = patch & visible
    require(keep.sum()>=530 and keep.sum()>=.95*patch.sum())
    x,y = dx[keep],dy[keep]
    basis = np.column_stack([np.ones(len(x)),x,y,x*x,x*y,y*y])
    fit,_,rank,_ = np.linalg.lstsq(basis,depth[keep],rcond=None)
    residual = depth[keep]-basis@fit
    require(rank==6 and np.std(residual)<.85 and np.ptp(x)>1.9 and np.ptp(y)>1.25)
    z = fit[0]
    for _ in range(3):
        b = (offset(z)-centre)/38.
        require(abs(b)<.25)
        z = fit[0]+b*fit[1]+b*b*fit[3]
    xyz = (r+offset(z)*slope)*z-anchor
    require(abs(xyz[0]-u)<1.e-6 and 100.<z<170.)
    return xyz[1:],offset(z),int(keep.sum()),float(np.std(residual))


def along_curve(curve,reference):
    """Interpolate on a measured cross-section with signed, forward-only samples."""
    curve = np.asarray(curve,dtype=float)
    require(curve.ndim==2 and curve.shape[1]==2 and len(curve)>=12
            and np.isfinite(curve).all() and np.all(curve[0]==0.))
    steps = np.diff(curve,axis=0)
    seg = np.linalg.norm(steps,axis=1)
    require((steps[:,0]<-.10).all() and seg.max()<3.5 and np.max(abs(steps[:,1]/steps[:,0]))<.60)
    arc = np.r_[0.,seg.cumsum()]
    goal,full = reference
    require(8.9<goal<9.3 and 11.2<full<11.6 and abs(arc[-1]-full)<.30
            and arc[-3]>goal and abs(arc[-1]/.865-13)<=.45)
    j = int(np.searchsorted(arc,goal))
    require(2<=j<len(arc)-2 and max(seg[j-2:j+1])<1.65)
    v,h = curve[j-1]+steps[j-1]*((goal-arc[j-1])/seg[j-1])
    require(-9.3<v<-8.6 and abs(h)<1.5)
    return float(v),float(h),float(arc[-1])


def section(inputs,ref,far,axes,half,geometry,cal):
    pixels,rim = skin_pixels(inputs,ref)
    edge = pixels[-1]
    anchor = 1000.*far@axes.T
    u = geometry['lateral']
    end = float(np.polyval(edge,2.))
    levels = np.linspace(4.,end-6.,16)
    samples = [point_at(pixels,ref,anchor,axes,u,d) for d in levels]
    strip = np.array([s[0] for s in samples])
    strip[:,1] += half+geometry['bias_mm']
    last = lip(*pixels[:3],rim,edge,ref,far,axes,u)
    curve = np.vstack(([0.,0.],strip,last))
    v,h,arc_mm = along_curve(curve,cal['arc_mm'])
    return [u,v-.10,h],dict(arc_mm=arc_mm,curve_mm=curve.tolist(),min_samples=min(s[2] for s in samples),
                            max_scatter_mm=max(s[3] for s in samples))


def observe(inputs,constants,fixed):
    cal,geometry,shape = fixed
    ref = datum(*inputs,36)
    raw = tip.estimate(*inputs,constants[0])
    require(raw.get('jaw')=='closed' and 'front_m' in raw)
    refined = arc.sensor.tool(inputs,ref,raw['tip_m'],geometry['profile'],shape)
    far,axes,half,check = reference_frame(inputs,ref,geometry['rim'],geometry['bearing'])
    origin,shift = fixed_rim(far,axes,cal['centres_m'])
    local,quality = section(inputs,ref,origin,axes,half,geometry,cal)
    point = origin+.001*(np.asarray(local)@axes)
    blade = refined['tip_m']
    chart = dict(tip_m=blade,axes=axes.tolist(),far_m=origin.tolist(),half_mm=half,
                 shift_mm=shift,depth_check_mm=check,local_mm=local,**quality)
    mark = dict(prefix=0,point_m=point.tolist(),displacement_m=(point-blade).tolist(),
                cross_checked=False)
    return dict(jaw='closed',mode='measured',uncut_hypothesis=True,landmark=mark,chart=chart,
                tip_m=blade,rough_m=raw['tip_m'],profile=refined)


@contextmanager
def channel(offsets,fit):
    with patch.object(work,'__file__',__file__),work.channel(offsets,fit) as reader:
        yield reader


if __name__=='__main__':
    fixed = calibration()
    with patch.object(arc.sensor,'boundary',arc.arc.boundary), \
            patch.object(work,'observe',lambda inputs,constants:observe(inputs,constants,fixed)):
        work.worker()
