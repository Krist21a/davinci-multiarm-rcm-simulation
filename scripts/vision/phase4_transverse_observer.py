"""Unprinted sheet corner transport with a separate optical jaw veto. No actuator inputs."""
import numpy as np
from scipy import ndimage

import phase4_surface_transport as local


def require(condition):
    if not condition:
        raise ValueError('invalid transverse observation')


def unit(u):
    u = np.asarray(u,float)
    require(u.shape==(3,) and np.isfinite(u).all() and abs(np.linalg.norm(u)-1.)<1.e-6)
    return u


def missing():
    return dict(action='missing',usable=False,pair=None,rows=[],e_out_mm=None,MAD_out_mm=None,
                ref_mm=[],cur_mm=[])


def action(value):
    return 'would_pull' if value>.12 else 'overstretch_veto' if value<-.12 else 'in_band'


def span(a,b,u):
    """Retain depth, length and row checks. Measure only the transverse component in millimetres."""
    u = unit(u)
    readings = []
    for points in (a,b):
        xyz = np.asarray(points,float)
        require(xyz.shape==(4,4,3) and np.isfinite(xyz).all())
        vector = 1000.*(xyz[:,2]-xyz[:,0])
        length = np.linalg.norm(vector,axis=1)
        width = vector@u
        ok = (xyz[:,0,2]>0.)&(xyz[:,2,2]>0.)&(length>=8.)&(length<=18.)&(width>=8.)&(width<=18.)
        readings.append(np.where(ok,width,np.nan))
    ref,now = readings
    good = np.flatnonzero(np.isfinite(ref)&np.isfinite(now))
    if len(good)<3:
        return missing()
    diff = ref[good]-now[good]
    value = float(np.median(diff))
    mad = float(np.median(abs(diff-value)))
    return dict(action=action(value) if mad<=.15 else 'dispersion',usable=mad<=.15,
                pair=[1,14],rows=(good+4).tolist(),e_out_mm=value,MAD_out_mm=mad,
                ref_mm=ref[good].tolist(),cur_mm=now[good].tolist())


def corner(image,centre):
    """The upper end of the largest continuous face in the parked WORK view."""
    rgb,z = image
    require(rgb.shape==z.shape+(3,) and z.ndim==2)
    labels,n = ndimage.label(local.face(rgb))
    if not n:
        return None
    sizes = np.bincount(labels.ravel())[1:]
    if (sizes==sizes.max()).sum()!=1:
        return None
    y,x = np.nonzero(labels==1+sizes.argmax())
    top = y<y.min()+4
    x,y = x[top],y[top]
    if len(x)<4 or len(np.unique(y))!=4 or np.ptp(x)>local.RADIUS or min(y.min(),x.min())==0:
        return None
    uv = np.array([np.median(x),np.median(y)])
    depths = z[y,x]
    ok = np.isfinite(depths)&(depths>0.)
    if ok.sum()<max(4,len(x)*.75) or np.linalg.norm(uv-centre)>local.RADIUS+local.SEARCH:
        return None
    depth = float(np.median(depths[ok]))
    return dict(uv=uv.tolist(),z=depth,points=int(ok.sum()))


def agrees(measurement,other,jaw_mm,corner_mm):
    """Both visual axes must agree. Jaw motion can only veto the sheet measurement."""
    return bool(measurement['usable'] and other['usable'] and measurement['rows']==other['rows']
                and measurement['action']==other['action']==action(jaw_mm)==action(corner_mm)
                and abs(measurement['e_out_mm']-other['e_out_mm'])<=.15
                and abs(jaw_mm-corner_mm)<=.30 and abs(measurement['e_out_mm']-corner_mm)<=.30)


def observe(ref,stock,metal,anchor,inner,k,scale,u,chord):
    """Track a physical boundary, then remeasure the surface at all transported locations."""
    u,chord = unit(u),unit(chord)
    xyz = np.asarray(anchor,float)
    inner = np.asarray(inner,float)
    require(xyz.shape==(4,4,3) and inner.shape==(4,3) and np.isfinite(xyz).all()
            and np.isfinite(inner).all() and u@chord>=np.cos(np.deg2rad(2.)))
    before,after = np.zeros_like(xyz),np.zeros_like(xyz)
    before[:,2],after[:,2] = xyz[:,2],inner
    rows = np.flatnonzero(xyz[:,0,2]>0.)
    out = dict(reference=before.tolist(),current=after.tolist(),corner=missing(),guarded=missing(),
               chord=missing(),jaw=None,corners=None,jaw_mm=None,corner_mm=None)
    if len(rows)<3:
        return out
    pixels = local.rays(xyz[rows,0],k)
    centre = np.median(pixels,axis=0)
    a,b = (corner(frame,centre) for frame in (ref,stock))
    if a is None or b is None:
        return out
    out['corners'] = [a,b]
    delta = np.subtract(b['uv'],a['uv'])
    if max(abs(delta))>=local.SEARCH:
        return out
    for i,p in zip(rows,pixels,strict=True):
        left,right = local.lift(ref,p,k),local.lift(stock,p+delta,k)
        if left is not None and right is not None:
            before[i,0],after[i,0] = left,right
    measured,second = (span(before,after,axis) for axis in (u,chord))
    out.update(reference=before.tolist(),current=after.tolist(),corner=measured,chord=second)
    jaw = out['jaw'] = local.track(ref,metal,centre,'jaw',scale)
    if jaw and jaw['valid']:
        # Compare motion along the same projected axis. Only tissue supplies metric depth.
        def project(uv):
            return float(-1000.*a['z']*(np.asarray(uv)/k[:2])@u[:2])
        out['jaw_mm'] = project(jaw['forward']['uv'])
        out['corner_mm'] = project(delta)
        if agrees(measured,second,out['jaw_mm'],out['corner_mm']):
            out['guarded'] = measured
    return out
