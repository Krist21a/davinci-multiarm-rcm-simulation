"""Recover both ends of the exposed entrance wall in a single native WORK frame."""
from math import tan,radians
import numpy as np

from phase4_plain_read import face,wall,Unreadable
from phase4_narrow_observer import fingerprint

SHAPE = (1088,1152)
C = np.array([575.5,543.5])
F = 960./tan(radians(18.))
SIDES = ('left','right')
METHODS = ('pixel','contour','plane')


def need(ok,why):
    if not ok:
        raise Unreadable(why)


def project(x):
    need(np.shape(x)==(3,) and np.isfinite(x).all() and .10<x[2]<.17,'depth')
    return C-F*x[:2]/x[2]


def ray(uv):
    return np.array([*(C-uv)/F,1.])


def unit(x):
    length = np.linalg.norm(x)
    need(np.isfinite(length) and length>1.e-9,'axis')
    return x/length


def basis(chart):
    need(chart and chart['observed'] and chart['state']=='remote','no parked chart')
    p = np.array(chart['front_m'])
    u,v = np.array(chart['u']),np.array(chart['v'])
    need(u.shape==v.shape==(3,) and np.allclose(np.array([u,v])@np.array([u,v]).T,np.eye(2),atol=1.e-5),
         'invalid direction')
    o = project(p)
    h = unit(project(p+.001*u)-o)
    d = np.array([h[1],-h[0]])
    need(h[0]>.7 and (project(p-.001*v)-o)@d>3.,'unexpected view')
    return o,h,d,np.cross(u,v),u


def line_fit(samples):
    a = np.array(samples)
    need(len(a)>=5 and np.ptp(a[:,0])>=8.,'short rim')
    m,c = np.polyfit(a[:,0],a[:,1],1)
    need(abs(m)<1. and np.std(a[:,1]-m*a[:,0])<1.25,'irregular rim')
    return float(c),float(m)


def corner(sign,frame,window):
    """Fit the upper and lower lip along the same side and intersect the free end."""
    o,h,d,normal,u = frame
    xy,s,t,z,skin,rim,good = window
    b = sign*s
    part = (b>=5.)&(b<=36.)&(t>13.)&(t<70.)&rim
    need(part.sum()>=130,'side wall missing')
    # Use full strips of wall pixels. Thin, slanted inner wall fragments are not the outer lip.
    bands = []
    for j in range(6,34,2):
        q = part&(b>=j)&(b<j+2)
        if q.sum()>=14:
            bands.append((j+1.,float(np.median(t[q]))))
    need(len(bands)>=6 and 8.<bands[0][0]<20.,'missing outer lip')
    seed = bands[0][0]-1.
    samples = [(x-seed,y) for x,y in bands if x-seed<=14.]
    centre,slope = line_fit(samples)
    need(20.<centre<64.,'unsupported entrance')
    # Project the chart normal through this corner. At the free end it is the direction
    # along which a wall spans the two visible surfaces.
    near = o+h*sign*seed+d*centre
    view = ray(near)
    vertical = unit(project(.13*view+.0005*normal)-near)
    need(vertical@d>.95,'foreshortened wall')
    drift = sign*float(vertical@h)/float(vertical@d)
    dist = b-drift*(t-centre)
    zone = (abs(t-centre)<=4.)&(abs(dist-seed)<5.)
    outside = zone&~(skin|rim)
    inside = zone&rim
    need(outside.sum()>=14 and inside.sum()>=14 and not np.any(zone&skin&(dist>dist[inside].min()+1.)),'occluded end')
    # Sloped slits can expose skin immediately behind the lip. A strip wider than one pixel is ambiguous.
    lo,hi = float(dist[outside].max()),float(dist[inside].min())
    need(-.45<=hi-lo<=1. and abs((lo+hi)/2-seed)<2.5,'ambiguous edge')
    edge = (hi+lo)/2.
    centre += slope*(edge-seed)
    edge += drift*slope*(edge-seed)
    # Check that two independently visible strips meet at this end.
    along = b-edge
    down = t-centre-slope*along
    strip = (along>1.)&(along<16.)&(abs(down)<8.)&rim
    need(strip.sum()>=112 and float(np.mean(good[strip]))>=.85,'invalid depth support')
    core = strip&good
    span = np.percentile(down[core],[2,98])
    need(-8.<span[0]<-3. and 3.<span[1]<8.,'unresolved thickness')
    at = o+h*sign*edge+d*centre
    # Depth estimates use only visible rim rays. Compare unrestricted local plane
    # extrapolation to an orientation-constrained fit to the chart.
    dz = z[core]*1000.
    design = np.column_stack((np.ones(len(dz)),along[core],t[core]-centre))
    coef = np.linalg.lstsq(design,dz,rcond=None)[0]
    residual = dz-design@coef
    need(np.std(residual)<.9 and .10<coef[0]*.001<.17,'noisy or folded wall')
    rays = np.column_stack(((C-xy[core])/F,np.ones(len(dz))))
    tangent = unit(np.cross(u,normal))
    denom = float(ray(at)@tangent)
    need(abs(denom)>.7,'grazing depth')
    adjusted = dz*(rays@tangent)/denom
    depth = float(np.mean(adjusted))
    need(100.<depth<170. and abs(coef[0]-depth)<.55,'inconsistent depth')
    pixel = o+h*sign*hi+d*centre
    xyz = dict(pixel=ray(pixel)*depth,contour=ray(at)*depth,plane=ray(at)*coef[0])
    return dict(xy=at.tolist(),xyz_mm={k:v.tolist() for k,v in xyz.items()},
                skin_pixels=int((zone&skin).sum()),bracket_px=[lo,hi],wall_samples=len(dz),thickness_px=float(np.ptp(span)),
                rms_mm=float(np.std(residual)),depth_spread_mm=float(abs(coef[0]-depth)),
                free_end_px=edge)


def observe(pixels,result):
    rgb,z,valid = pixels
    need(z.shape==valid.shape==SHAPE and rgb.shape==(*SHAPE,3) and rgb.dtype==np.uint8
         and z.dtype==np.float32 and valid.dtype==bool and result['digest']==fingerprint(pixels)
         and np.array_equal(valid,z>0) and result['bound'] and result['jaw']=='closed','unbound frame')
    out = dict(digest=result['digest'],sides={},missing={},authority=False)
    try:
        frame = basis(result['chart'])
        o,h,d = frame[:3]
        x0,y0 = np.rint(o).astype(int)
        need(90<=x0<SHAPE[1]-90 and 90<=y0<SHAPE[0]-90,'out of view')
        yy,xx = np.mgrid[y0-90:y0+91,x0-90:x0+91]
        xy = np.stack([xx.ravel(),yy.ravel()],axis=1)
        depth = z[yy,xx]
        good = valid[yy,xx]&np.isfinite(depth)&(depth>.10)&(depth<.17)
        window = (xy,(xy-o)@h,(xy-o)@d,depth.ravel(),face(rgb[yy,xx]).ravel(),
                  wall(rgb[yy,xx]).ravel(),good.ravel())
    except Unreadable as exc:
        out['missing'] = dict.fromkeys(SIDES,str(exc))
        return out
    for name,sign in zip(SIDES,(-1,1),strict=True):
        try:
            out['sides'][name] = corner(sign,frame,window)
        except Unreadable as exc:
            out['missing'][name] = str(exc)
    return out


def sectors(pose,blade):
    """Two native 0.5 to 0 rad closures, in world mm. No contact or mesh inputs."""
    need(np.shape(pose)==(3,4) and np.isfinite(pose).all() and len(blade)==2,'blade')
    R,q = pose[:,:3],pose[:,3]
    need(np.allclose(R.T@R,np.eye(3),rtol=0.,atol=1.e-6) and np.linalg.det(R)>0.,'rotation')
    triangles = []
    for pivot,axis in blade:
        p,k = R@pivot+q,R@axis
        need(abs(np.linalg.norm(k)-1.)<1.e-6 and .009<np.linalg.norm(p-q)<.025,'pivot')
        v = q-p
        t = np.linspace(.5,0.,11)[:,None]
        c = np.cos(t)
        tips = p+c*v+np.sin(t)*np.cross(k,v)+(1.-c)*(v@k)*k
        triangles.extend([[p,a,b] for a,b in zip(tips[:-1],tips[1:],strict=True)])
    return np.array(triangles)*1000.


def distances(points,triangles):
    """Closest point on the triangle interior or one of its three edges, in mm."""
    pts,tr = np.asarray(points,float),np.asarray(triangles,float)
    need(pts.ndim==2 and pts.shape[1]==3 and len(pts)>0 and np.isfinite(pts).all() and
         tr.shape==(20,3,3) and np.isfinite(tr).all(),'invalid projection')
    a,b,c = tr.transpose(1,0,2)
    n = np.cross(b-a,c-a)
    norm = np.linalg.norm(n,axis=1)
    need(np.all(norm>1.e-9),'degenerate triangle')
    n = n/norm[:,None]
    def dot(x,y):
        return np.sum(x*y,axis=-1)
    d = pts[:,None,:]-a
    inside = np.ones(d.shape[:2],bool)
    edges = []
    for x,y in ((a,b),(b,c),(c,a)):
        v,z = y-x,pts[:,None,:]-x
        inside &= dot(np.cross(v,z),n)>=0.
        off = z-np.clip(dot(z,v)/dot(v,v),0.,1.)[:,:,None]*v
        edges.append(np.linalg.norm(off,axis=-1))
    return np.minimum(np.min(edges,axis=0),np.where(inside,abs(dot(d,n)),np.inf)).min(axis=1)


def world(pair,station):
    need(len(pair)==2 and pair[0]['digest']!=pair[1]['digest'] and
         all(not x['authority'] and not x['missing'] and list(x['sides'])==list(SIDES) for x in pair),
         'incomplete bilateral views')
    xyz = np.asarray([[[s['xyz_mm'][m] for m in METHODS] for s in x['sides'].values()] for x in pair])
    need(xyz.shape==(2,2,3,3) and np.isfinite(xyz).all() and
         np.all((xyz[...,2]>100.)&(xyz[...,2]<170.)),'unverified depth')
    R = np.asarray(station['cam_R'])
    need(np.allclose(R.T@R,np.eye(3),rtol=0.,atol=1.e-6) and np.linalg.det(R)>0.,'camera')
    return xyz@R.T+1000.*np.asarray(station['cam_t'])
