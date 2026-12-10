"""Pure optical working-view extraction and bounded ECM steering for S2-C/M6b."""
import math

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize

TRACKING_DEADBAND_PX = 18.
EDGE_MARGIN_PX = 64.
CLEARANCE_PX = 10.
MAX_STEP_DEG = 1.25
RATE_DISK_DEG = 1.25
ENVELOPE_MID_DEG = np.array([1.25,1.5])
ENVELOPE_HALF_DEG = np.array([3.25,3.0])
ROI_MARGIN_PX = 64
MIN_OBJECT_PX = 8
NEAR_BANK_MARGIN_M = .008


def _xy(mask):
    v,u = np.nonzero(mask)
    return np.column_stack((u,v)).astype(float)


def extract(depth,mask,tile_origin,tool_uv=None,*,detector=None):
    zfull = np.asarray(depth)
    label = np.asarray(mask)
    if zfull.ndim!=2 or label.ndim!=2 or not np.issubdtype(label.dtype,np.integer):
        raise ValueError('native depth and integer slit tile required')
    origin = np.asarray(tile_origin,dtype=float)
    if origin.shape!=(2,) or not np.isfinite(origin).all():
        raise ValueError('full-native tile origin required')
    ox,oy = np.rint(origin).astype(int)
    th,tw = label.shape
    H,W = zfull.shape
    if ox<0 or oy<0 or ox+tw>W or oy+th>H:
        raise ValueError('slit tile outside native depth')
    z = zfull[oy:oy+th,ox:ox+tw]
    valid = np.isfinite(z)&(z>0)
    banks = []
    parts = []
    for cls in (2,3):
        pts = _xy((label==cls)&valid)
        if not len(pts):
            return None
        banks.append(pts)
        parts.append((label==cls)&valid)
    allbank = np.concatenate(banks)
    bank_z = np.concatenate([z[m] for m in parts])
    bank_depth = float(np.median(bank_z))
    native_bank = allbank+origin
    u = native_bank[:,0];v = native_bank[:,1]
    bank_bounds = [[float(min(u)),float(min(v))],[float(max(u)),float(max(v))]]
    center = np.array([float(np.median(u)),float(np.median(v))])
    points = [native_bank]
    tool = None
    if tool_uv is not None:
        tool = np.asarray(tool_uv,dtype=float)
        if tool.shape!=(4,2) or not np.isfinite(tool).all():
            tool = None
        else:
            points.append(tool)
    pts = np.concatenate(points)
    lo = pts.min(0);hi = pts.max(0)
    x0 = max(0,int(np.floor(lo[0]-ROI_MARGIN_PX)))
    y0 = max(0,int(np.floor(lo[1]-ROI_MARGIN_PX)))
    x1 = min(W,int(np.ceil(hi[0]+ROI_MARGIN_PX+1)))
    y1 = min(H,int(np.ceil(hi[1]+ROI_MARGIN_PX+1)))
    if x1<=x0 or y1<=y0:
        return None
    zroi = zfull[y0:y1,x0:x1]
    near = np.isfinite(zroi)&(zroi>0)&(zroi<bank_depth-NEAR_BANK_MARGIN_M)
    sx0,sx1 = max(x0,ox),min(x1,ox+tw)
    sy0,sy1 = max(y0,oy),min(y1,oy+th)
    if sx1>sx0 and sy1>sy0:
        rx,ry = sx0-x0,sy0-y0
        tx,ty = sx0-ox,sy0-oy
        near[ry:ry+sy1-sy0,rx:rx+sx1-sx0] &= label[ty:ty+sy1-sy0,tx:tx+sx1-sx0]!=4
    if detector is not None:
        dmask,dorigin = detector
        dmask = np.asarray(dmask,dtype=bool)
        dorigin = np.asarray(dorigin,dtype=float)
        if dmask.ndim!=2 or dorigin.shape!=(2,) or not np.isfinite(dorigin).all():
            raise ValueError('detector visible mask and full-native origin required')
        dox,doy = np.rint(dorigin).astype(int)
        dh,dw = dmask.shape
        sx0,sx1 = max(x0,dox),min(x1,dox+dw)
        sy0,sy1 = max(y0,doy),min(y1,doy+dh)
        if sx1>sx0 and sy1>sy0:
            rx,ry = sx0-x0,sy0-y0
            tx,ty = sx0-dox,sy0-doy
            near[ry:ry+sy1-sy0,rx:rx+sx1-sx0] &= ~dmask[ty:ty+sy1-sy0,tx:tx+sx1-sx0]
    cc,_ = ndimage.label(near,structure=np.ones((3,3),int))
    objects = []
    for i,box in enumerate(ndimage.find_objects(cc),1):
        if box is None:
            continue
        yy,xx = box
        one = cc[box]==i
        count = int(one.sum())
        if count<MIN_OBJECT_PX:
            continue
        vals = zroi[box][one]
        vals = vals[np.isfinite(vals)&(vals>0)]
        if not len(vals):
            continue
        a = [float(x0+xx.start),float(y0+yy.start)]
        b = [float(x0+xx.stop-1),float(y0+yy.stop-1)]
        objects.append((a,b,float(np.median(vals))))
    return dict(center=center.tolist(),bank_bounds=bank_bounds,
                bounds=[[float(lo[0]),float(lo[1])],[float(hi[0]),float(hi[1])]],
                depth=bank_depth,objects=objects,shape=[int(W),int(H)],
                tool_uv=None if tool is None else tool.tolist())


def pixel_jacobian(focal,shape,uv,z,axes,pivot,R,t):
    """d(pixel)/d(degree) for a stationary measured point rotated about the RCM."""
    uv = np.asarray(uv,dtype=float);axes = np.asarray(axes,dtype=float)
    R = np.asarray(R,dtype=float);t = np.asarray(t,dtype=float);pivot = np.asarray(pivot,dtype=float)
    if uv.shape!=(2,) or axes.shape!=(2,3) or R.shape!=(3,3) or t.shape!=(3,) or pivot.shape!=(3,) or not 0<z:
        raise ValueError('invalid optical Jacobian support')
    pp = np.asarray(shape,dtype=float)/2
    p = np.r_[(pp-uv-.5)*z/focal,z]
    dp = -R.T@np.cross(axes,R@p+t-pivot).T
    return -np.deg2rad(1.)*focal*(dp[:2]-p[:2,None]*dp[2]/z)/z


def view_error(obs,anchor,clearance_px=CLEARANCE_PX,edge_margin_px=EDGE_MARGIN_PX):
    lo,hi = [np.asarray(x,dtype=float) for x in obs['bounds']]
    pad = clearance_px
    nearby,threats = False,[]
    for a,b,z in obs['objects']:
        a,b = np.asarray(a),np.asarray(b)
        distance = np.r_[hi+pad-a,b-(lo-pad)]
        nearby |= distance.min()>=-3*pad
        if distance.min()>=0:
            k = int(np.argmin(distance))
            desired = np.zeros(2)
            desired[k%2] = (1 if k<2 else -1)*(distance[k]+1)
            threats.append((distance[k],desired,(a+b)/2,z))
    if threats:
        _,desired,center,z = max(threats,key=lambda x:x[0])
        return 'parallax',desired,center,z
    pad = edge_margin_px
    edge = np.maximum(0.,pad-lo)-np.maximum(0.,hi+pad+1-np.asarray(obs['shape'],dtype=float))
    if np.any(edge):
        return 'edge',edge,np.asarray(obs['center'],dtype=float),float(obs['depth'])
    diff = np.asarray(anchor,dtype=float)-np.asarray(obs['center'],dtype=float)
    if not nearby and np.linalg.norm(diff)>TRACKING_DEADBAND_PX:
        return 'tracking',diff,np.asarray(obs['center'],dtype=float),float(obs['depth'])
    return None


def project_disk(J,desired,q,limits,radius):
    """Bounded least squares in angular headroom and the rate disk."""
    J = np.asarray(J,dtype=float);desired = np.asarray(desired,dtype=float)
    q = np.asarray(q,dtype=float);limits = np.asarray(limits,dtype=float)
    lower = np.maximum(-limits-q,-radius)
    upper = np.minimum(limits-q,radius)
    if np.any(lower>0) or np.any(upper<0):
        raise ValueError('ECM already outside angular envelope')
    unconstrained = np.linalg.solve(J,desired)
    start = np.clip(unconstrained,lower,upper)
    start *= min(1.,radius/max(np.linalg.norm(start),1e-12))
    scale = max(1.,desired@desired)
    fit = minimize(lambda d:np.sum((J@d-desired)**2)/scale,start,
                   jac=lambda d:2*J.T@(J@d-desired)/scale,bounds=list(zip(lower,upper)),
                   constraints=[dict(type='ineq',fun=lambda d:radius**2-d@d,jac=lambda d:-2*d)],
                   method='SLSQP',options={'ftol':1e-10})
    if not fit.success:
        raise ValueError('no converged bounded ECM solution')
    step = np.clip(fit.x,lower,upper)
    return step*min(1.,radius/max(np.linalg.norm(step),1e-12))


def clearance(obs,offsets=None):
    if obs is None or not obs.get('objects'):
        return None
    center = np.asarray(obs['center'],dtype=float)
    tool = obs.get('tool_uv')
    pts = None
    if tool is not None:
        pts = np.asarray(tool,dtype=float)
        if pts.shape!=(4,2) or not np.isfinite(pts).all():
            pts = None
    if pts is None and offsets is not None:
        old = np.asarray(offsets,dtype=float)
        if old.shape==(4,2) and np.isfinite(old).all():
            pts = center+old
    if pts is None:
        return None
    vals = []
    for a,b,z in obs['objects']:
        a,b = np.asarray(a,dtype=float),np.asarray(b,dtype=float)
        oc = (a+b)/2
        radius = max(b-a)/2
        chart_point = np.clip(oc,*obs['bank_bounds'])
        targets = np.vstack((pts,chart_point))
        vals.append(float(np.min(np.linalg.norm(oc-targets,axis=1))-radius))
    return min(vals) if vals else None


def _axes(q,rig):
    q = np.asarray(q,dtype=float)
    trans = np.array([rig['transverse_x'],rig['transverse_y']],dtype=float)
    shaft = np.asarray(rig['axis_home'],dtype=float)+np.tan(np.deg2rad(q[:2]))@trans
    return np.cross(shaft,trans)/(shaft@shaft)/np.cos(np.deg2rad(q[:2]))[:,None]**2


def steer(obs,offsets,anchor,q,R,t,focal,rig):
    """Return (JSON-safe request, recalled offsets), or (None, offsets).

    Four current tool keypoints are protected when present. Without them, the caller's
    last four offsets may direct exactly one protected new exposure; they never create a
    cutting permit by themselves.
    """
    if obs is None:
        raise ValueError('no measured optical working view')
    center = np.asarray(obs['center'],dtype=float)
    tool = obs.get('tool_uv')
    if tool is not None:
        pts = np.asarray(tool,dtype=float)
        if pts.shape!=(4,2) or not np.isfinite(pts).all():
            raise ValueError('invalid protected tool keypoints')
        offsets = pts-center
    elif offsets is not None:
        old = np.asarray(offsets,dtype=float)
        if old.shape!=(4,2) or not np.isfinite(old).all():
            raise ValueError('invalid recalled protected offsets')
        pts = center+old
        offsets = old.copy()
    else:
        raise ValueError('no current or recalled protected exposure direction')
    q = np.asarray(q,dtype=float)
    if q.shape[0]<2 or not np.isfinite(q[:2]).all():
        raise ValueError('invalid ECM state')
    axes = _axes(q,rig)
    pivot = np.asarray(rig['rcm_world'],dtype=float)
    shape = obs['shape']
    jac = lambda uv,z:pixel_jacobian(focal,shape,uv,z,axes,pivot,R,t)
    bg = jac(center,obs['depth'])
    pad = CLEARANCE_PX
    threats = []
    for a,b,z in obs['objects']:
        a,b = np.asarray(a),np.asarray(b)
        oc = (a+b)/2
        radius = max(b-a)/2+pad
        chart_point = np.clip(oc,*obs['bank_bounds'])
        targets = np.vstack((pts,chart_point))
        dist = np.linalg.norm(oc-targets,axis=1)
        if np.min(dist)<radius:
            threats.append((radius-np.min(dist),oc,z,radius,targets))
    if threats:
        _,oc,z,radius,targets = max(threats,key=lambda x:x[0])
        J = jac(oc,z)-bg
        if not np.isfinite(J).all() or np.linalg.cond(J)>20:
            raise ValueError('unobservable foreground parallax')
        vectors = oc-targets
        lengths = np.linalg.norm(vectors,axis=1)
        away = np.sum(vectors/np.maximum(lengths[:,None],1.)*np.maximum(0.,radius-lengths)[:,None],axis=0)
        if np.linalg.norm(away)<1.:
            away = oc-center
        if np.linalg.norm(away)<1.:
            raise ValueError('foreground has no directed optical escape')
        direction = away/np.linalg.norm(away)
        along = vectors@direction
        disc = radius**2-np.sum(vectors*vectors,axis=1)+along**2
        distance = max((-a+np.sqrt(d) for a,d in zip(along,disc) if d>=0),default=0.)
        mode,desired = 'parallax',direction*(1.+distance)
    else:
        request = view_error(dict(obs,objects=[]),anchor)
        if request is None:
            return None,offsets
        mode,desired,uv,z = request
        J = jac(uv,z)
        if mode=='parallax':
            J -= bg
    if not np.isfinite(J).all() or np.linalg.cond(J)>20:
        raise ValueError('unobservable ECM correction')
    delta = project_disk(J,desired,q[:2]-ENVELOPE_MID_DEG,ENVELOPE_HALF_DEG,RATE_DISK_DEG)
    endpoint = desired-J@delta
    if np.linalg.norm(desired)-np.linalg.norm(endpoint)<1.:
        raise ValueError('insufficient legal ECM headroom for pixel error')
    actual = q[:2]+delta
    if np.any(np.abs(actual-ENVELOPE_MID_DEG)>ENVELOPE_HALF_DEG+1e-9):
        raise ValueError('ECM endpoint outside angular envelope')
    if np.linalg.norm(delta)>MAX_STEP_DEG+1e-9:
        raise ValueError('ECM rate envelope violated')
    request = dict(mode=mode,desired=[float(x) for x in desired],delta_deg=[float(x) for x in delta],
                   clearance_px=clearance(obs,offsets))
    return request,np.asarray(offsets,dtype=float)
