"""Measure a closed blade and a deformed unprinted surface in one WORK shutter."""
import math

import numpy as np

import phase4_closed_profile as contour
import phase4_rim_profile as wall
from phase4_open_distance import edge
from phase4_plain_read import datum, face, require
from phase4_open_distance_v2 import FOCAL, ray, intersect

DISTANCE = .10  # mm before the material diagonal, for this archived fixture only


def clipped(inputs,rows):
    """A notch cut into the left outline must be bordered by visible, valid skin."""
    rgb,z,valid = inputs
    y = rows[:,2].astype(int)
    x = (rows[:,0]-.5).astype(int)
    skin = face(rgb[y,x][None,:,:])[0]
    # The calibrated distal left edge widens monotonically. A reversal
    # without an actual foreground surface never licenses a clipped fit.
    notch = rows[:19,0]-np.minimum.accumulate(rows[:19,0])
    if notch.max()<2. or not skin[:19][notch>=2.].any():
        return np.zeros(len(rows),bool)
    peak = int(notch.argmax())
    require(skin[peak])
    lo,hi = peak,peak+1
    while lo>0 and skin[lo-1]:
        lo -= 1
    while hi<len(rows) and skin[hi]:
        hi += 1
    require(6<=hi-lo<=16 and hi<=22 and lo>0)
    region = np.zeros(len(rows),bool)
    region[lo:hi] = True
    depths = z[y[region],x[region]]
    require(valid[y[region],x[region]].all() and np.all((.10<depths) & (depths<.17)))
    return region


def tool(inputs,ref,rough_m,profile):
    sections = contour.sections(*inputs,ref)
    rows = sections[contour.FIT]
    hidden = clipped(inputs,rows)
    if not hidden.any():
        return dict(contour.register(profile,sections,rough_m),hidden=0)
    model = np.asarray(profile,dtype=float)
    tip = np.asarray(rough_m,dtype=float)*1000.
    require(model.shape==(len(contour.LEVELS)+4,3) and np.max(abs(model))<12.
            and tip.shape==(3,) and 100.<tip[2]<160. and np.isfinite(tip).all())
    left,right,y,_,n = rows.T
    require(np.all((n>0) & (right-left>=n)) and np.all(np.diff(y)==-1))
    index = np.arange(3,75)
    right_ok = (index>=20) & (index<=39)
    depth_ok = (index<=39) & (right-left==n) & ~hidden
    samples = int(n[depth_ok].sum())
    require(depth_ok.sum()>=20 and samples>=720)
    scale = FOCAL/tip[2]
    weights = np.column_stack([(~hidden)*scale/.32,right_ok*scale/.32,np.sqrt(n)*depth_ok/.55])

    def residual(point):
        return contour.targets(rows,point)-contour.features(y,point)@model

    start = tip.copy()
    for _ in range(8):
        jac = np.stack([(residual(tip+e)-residual(tip-e))/.0002 for e in np.eye(3)*.0001],axis=-1)
        change,_,rank,_ = np.linalg.lstsq((jac*weights[...,None]).reshape(-1,3),
                                         -(residual(tip)*weights).ravel(),rcond=None)
        tip += change
        require(rank==3 and np.linalg.norm(tip-start)<=.25)
        if np.linalg.norm(change)<1.e-6:
            break
    err = residual(tip)
    gap = err[hidden,0]*scale
    require(gap.min()>=-5. and gap.max()<.60 and (gap < -1.).sum()>=4)
    rms = [float(np.sqrt(np.mean(v*v))) for v in
           (err[~hidden,0]*scale,err[right_ok,1]*scale,err[depth_ok,2])]
    require(np.linalg.norm(change)<.001 and max(rms[:2])<.60 and rms[2]<.22)
    return dict(tip_m=(tip*.001).tolist(),samples=samples,complete=int(depth_ok.sum()),
                rms=rms,hidden=int(hidden.sum()))


def unit(x):
    norm = np.linalg.norm(x)
    require(np.isfinite(norm) and norm>1.e-8)
    return x/norm


def direction(ref,far,mount,reference):
    """Resolve in-plane roll from the projected edge and fixed pivot-to-edge direction."""
    b = np.asarray(reference,dtype=float)
    require(b.shape==(3,) and abs(np.linalg.norm(b)-1.)<1.e-6 and .9<b[1]<1.)
    tangent = np.array([-math.cos(ref.angle),-math.sin(ref.angle),0.])
    plane = unit(np.cross(ray(ref,[0.,0.]),tangent))
    d = unit(far-mount['pivot_m'])
    inside = d-plane*(plane@d)
    require(inside@inside>b[0]**2+.01)
    u = inside*b[0]/(inside@inside)
    side = unit(np.cross(inside,plane))
    u += math.copysign(math.sqrt(1.-u@u),side@tangent)*side
    arm = d-b[0]*u
    v = (b[1]*arm-b[2]*np.cross(u,arm))/(1.-b[0]**2)
    frame = np.stack([u,v,np.cross(u,v)])
    require(u@tangent>.95 and np.allclose(frame@frame.T,np.eye(3),atol=1.e-6,rtol=0.))
    return frame


def reference_frame(inputs,ref,geom,b):
    width,_ = wall.thickness(*inputs,ref)
    calibrated = geom['blade']['flanks']
    original = calibrated['mount']
    offsets = wall.centre(ref,original['centre_px'],width-geom['width_px'])
    sight = ray(ref,offsets)
    far = intersect(sight,np.array(original['pivot_m']),original['radius_m'])
    axis,_,_ = edge(*inputs,ref)
    z,_ = wall.blade.flanks.surface(*inputs,ref,axis)
    discrepancy = float(np.linalg.norm(1000.*far-(z+calibrated['edge_shift_mm'])*sight))
    require(discrepancy<=.25)
    axes = direction(ref,far,original,b)
    require(np.linalg.norm(axes[0]-axis)<.04)
    normal = axes[2]
    projected = (ray(ref,[0.,110.])*normal[2]-normal)@[math.sin(ref.angle),-math.cos(ref.angle),0.]
    require(.8<projected<1.1)
    half = width/(2.*ref.scale*projected)
    require(.15<half<.45)
    return far,axes,half,discrepancy


def design(prefix):
    require(type(prefix) is int and prefix in (0,3,5,7))
    remaining = 13.5-prefix-(2 if prefix else 3)
    return np.array([1.,remaining,remaining*remaining])


def surface(inputs,ref,far,axes,transverse,longitudinal,half):
    """Fit the current skin. Select optical rays by plane intersection, not by noisy range."""
    rgb,z,valid = inputs
    y0,x0 = int(ref.y),int(ref.x)
    require(220<=y0<=z.shape[0]-80 and 100<=x0<=z.shape[1]-190)
    yy,xx = np.ogrid[y0-220:y0+80,x0-100:x0+190]
    c,s = math.cos(ref.angle),math.sin(ref.angle)
    u = c*(xx-ref.x)+s*(yy-ref.y)
    d = s*(xx-ref.x)-c*(yy-ref.y)
    i,j = np.nonzero((abs(u)<60.) & (d>5.) & (d<139.))
    y,x = yy[i,0],xx[0,j]
    rays = np.column_stack([(959.5-x)/FOCAL,(719.5-y)/FOCAL,np.ones(len(x))])@axes.T
    require(len(rays)>1000 and rays[:,2].min()>.15)
    anchor = 1000.*far@axes.T
    good = face(rgb[y,x][None,:,:])[0] & valid[y,x] & np.isfinite(z[y,x])
    noisy = z[y,x].astype(float)*1000.
    height = -half
    for _ in range(3):
        plane = (anchor[2]+height)/rays[:,2]
        du = plane*rays[:,0]-anchor[0]-transverse
        dv = plane*rays[:,1]-anchor[1]-longitudinal
        patch = (abs(du)<1.25) & (abs(dv)<.90)
        k = good & patch
        require(k.sum()>=500 and k.sum()>=.9*patch.sum() and np.ptp(du[k])>2. and np.ptp(dv[k])>1.5)
        h = np.column_stack([np.ones(k.sum()),du[k],dv[k]])
        measured = (noisy[k]-plane[k])*rays[k,2]
        coeff,_,rank,_ = np.linalg.lstsq(h,measured,rcond=None)
        require(rank==3 and np.std(h@coeff-measured)<.30 and np.linalg.norm(coeff[1:])<.25)
        height += coeff[0]
    require(abs(coeff[0])<.025 and abs(height+half)<.45)
    return float(height+half),int(k.sum())


def observe(inputs,prior,geometry):
    require(prior['jaw']=='closed' and prior['chart'] is not None and prior['landmark'] is not None)
    require(set(geometry)=={'rim','profile','bearing','along','lateral','bias_mm'})
    ref = datum(*inputs,36)
    refined = tool(inputs,ref,prior['tip_m'],geometry['profile'])
    far,axes,half,check = reference_frame(inputs,ref,geometry['rim'],geometry['bearing'])
    prefix = prior['landmark']['prefix']
    u = geometry['lateral']
    v = float(design(prefix)@geometry['along'])
    require(abs(u)<.15 and -10.<v<-3. and abs(geometry['bias_mm'])<.05)
    normal,samples = surface(inputs,ref,far,axes,u,v,half)
    local = [u,v-DISTANCE,normal+geometry['bias_mm']]
    point = far+.001*(np.asarray(local)@axes)
    tip = refined['tip_m']
    chart = dict(tip_m=tip,axes=axes.tolist(),far_m=far.tolist(),half_mm=half,samples=samples,
                 depth_check_mm=check,normal_mm=normal,local_mm=local)
    mark = dict(prefix=prefix,point_m=point.tolist(),displacement_m=(point-tip).tolist(),
                cross_checked=False)
    return dict(prior,rough_m=prior['tip_m'],tip_m=tip,profile=refined,chart=chart,landmark=mark)
