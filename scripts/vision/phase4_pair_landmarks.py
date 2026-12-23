"""Image-only, same-stamp framing of a closed blade and the visible cut wall. No actuation."""
import numpy as np

import phase4_field_contour as wide
import phase4_optical_tip as distal
import phase4_visible_rim as rim
import phase4_work_window as work
from phase4_plain_read import datum,face,Unreadable
from phase4_relative_cues import PIVOT

CENTER = (np.asarray(wide.SIZE)-1.)/2.
C = (np.asarray(work.FULL[::-1])-1.)/2.
RATIO = work.FOCAL/wide.FOCAL
LIMIT = wide.ALLOWANCE_M
NAMES = ('tip','pivot','front')


def need(ok,reason):
    if not ok:
        raise Unreadable(reason)


def uv(point):
    v = np.asarray(point)
    need(v.shape==(3,) and np.isfinite(v).all() and .10<v[2]<.17,'unsupported optical point')
    return CENTER-wide.FOCAL*v[:2]/v[2]


def unit(v):
    n = np.linalg.norm(v)
    need(np.isfinite(n) and n>1.e-10,'degenerate axis')
    return v/n


def lift(points,z):
    return np.column_stack(((C-points)/work.FOCAL,np.ones(len(points))))*z[:,None]


def pivot_estimates(arrays,offset,axis,tip):
    # The parked blade is approximately longitudinal. Derive that direction
    # from measured skin and the fixed edge, never from a joint angle.
    rgb,z,valid = arrays
    yy,xx = np.where(face(rgb)&valid&(z>.10)&(z<.17))
    need(len(xx)>=1200,'sparse sheet')
    pix = np.column_stack((xx,yy))+offset
    xyz = lift(pix,z[yy,xx])
    base = np.array([axis.x,axis.y])
    edge = np.stack((base,base+np.array([np.cos(axis.angle),np.sin(axis.angle)])))
    rays = lift(edge,np.ones(2))
    subset = (xx//16+yy//16)%4
    def solve(a):
        middle = a.mean(axis=0)
        m = a-middle
        values,axes = np.linalg.eigh(m.T@m/len(a))
        need(values[1]>1.e-6 and values[0]<(.002)**2,'poor plane')
        normal = axes[:,0]
        den = rays@normal
        need(np.min(abs(den))>.1,'grazing sheet')
        line = rays*((normal@middle)/den)[:,None]
        along = unit(np.cross(unit(line[1]-line[0]),normal))
        if along[2]<0.:
            along *= -1.
        return tip-np.linalg.norm(PIVOT)*along
    return [solve(xyz),*(solve(xyz[subset!=j]) for j in range(4))]


def support(arrays,offset,pivot):
    rgb,z,valid = arrays
    x,y = np.rint((uv(pivot)-CENTER)*RATIO+C-offset).astype(int)
    if not (3<=x<z.shape[1]-3 and 3<=y<z.shape[0]-3):
        return dict(metal=0)
    patch = np.s_[y-3:y+4,x-3:x+4]
    r,g,b = rgb[patch].astype(np.int16).transpose(2,0,1)
    values = z[patch]
    ok = valid[patch]&(b>r+5)&(b>g+2)&(values>.10)&(values<.17)
    return dict(metal=int(ok.sum()),surface_m=float(np.median(values[ok])) if ok.any() else None)


def margins(shape,points,bank,boxes):
    # Use wide-equivalent pixels for both calibrated perspective views.
    lo,hi = np.array(bank)
    a = np.vstack((points,lo,hi))
    edge = float(((np.asarray(shape[::-1])-1.)/(2.*RATIO)-abs(a-CENTER)).min())
    distances = []
    for p,q in boxes:
        # The enclosing rectangle also protects the strip between the two tool ends.
        gap = np.maximum(np.maximum(p-a.max(0),a.min(0)-q),0.)
        distances.append(float(np.linalg.norm(gap)))
    return dict(edge_px=edge,foreground_px=min(distances,default=None))


def clear(measurement,pad):
    x = measurement['foreground_px']
    return measurement['edge_px']>=pad and (x is None or x>pad+wide.policy.CLEARANCE_PX)


def observe(arrays,wide_result):
    rgb,z,v = arrays
    need(z.shape in (work.FULL,work.SHAPE) and rgb.shape==(*z.shape,3) and v.shape==z.shape
         and rgb.dtype==np.uint8 and z.dtype==np.float32 and v.dtype==bool and
         np.isfinite(z).all() and np.array_equal(z>0.,v) and not any(a.flags.writeable for a in arrays),
         'invalid native triplet')
    res = dict(authority=False,clear=False,reason='no wide corroboration')
    stage = 'wide'
    try:
        view = wide_result['view']
        blade = wide_result['blade']
        need(view and blade,'missing wide data')
        wide.measured.check_view(view)
        offset = np.array(work.ORIGIN[::-1] if z.shape==work.SHAPE else (0,0))
        raw = tuple(work.Window(a) for a in arrays) if z.shape==work.SHAPE else arrays
        stage = 'sheet edge'
        axis = datum(*raw,36)
        stage = 'closed tool'
        item = distal.distal(*raw,axis)
        need(item['jaw']=='closed','wrong jaw')
        tip = np.asarray(item['blade_m'])
        res.update(tip=uv(tip).tolist(),samples=item['samples'])
        stage = 'cut wall'
        try:
            wall = distal.current_front(*raw,axis)
        except Unreadable:
            wall = rim.front(*raw)
        front = uv(wall['front_m'])
        res.update(front=front.tolist(),wall_samples=wall['wall_samples'])
        stage = 'blade axis'
        pivots = pivot_estimates(arrays,offset,axis,tip)
        spread = float(max(np.linalg.norm(p-pivots[0]) for p in pivots))
        witnesses = [support(arrays,offset,p) for p in pivots]
        estimates = np.array([uv(p) for p in pivots])
        res.update(pivot=estimates[0].tolist(),spread_mm=spread*1000.,
                   supports=witnesses,refits=estimates[1:].tolist())
        stage = 'field'
        pad = float((wide.FOCAL+np.max(abs(uv(tip)-CENTER)))*LIMIT/(tip[2]-wide.REACH_M-LIMIT))
        boxes = [np.array([a,b]) for a,b,_ in view['objects']]
        points = np.vstack((uv(tip),estimates,front))
        zone = margins(z.shape,points,view['bank_bounds'],boxes)
        delta = float(np.linalg.norm(uv(tip)-blade['tip_px'])*tip[2]/wide.FOCAL)
        res.update(zone=zone,pad_px=pad,tip_disagreement_mm=delta*1000.)
        need(delta<=LIMIT and spread<=LIMIT,'view or fit disagreement')
        need(min(a['metal'] for a in witnesses)>=40,'unseen pivot')
        need(zone['edge_px']>=pad,'border')
        need(clear(zone,pad),'foreground')
        res.update(clear=True,reason='framed')
    except (ValueError,IndexError,np.linalg.LinAlgError) as exc:
        res['reason'] = str(exc) if str(exc)!='unsupported exposure' else stage
    return res
