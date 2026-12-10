"""Second-generation pure optical working-view extraction for S2-C/M6b."""
import numpy as np
from scipy import ndimage

from s2c_markerless_view_v1 import (TRACKING_DEADBAND_PX,EDGE_MARGIN_PX,CLEARANCE_PX,MAX_STEP_DEG,
    RATE_DISK_DEG,ENVELOPE_MID_DEG,ENVELOPE_HALF_DEG,ROI_MARGIN_PX,MIN_OBJECT_PX,
    pixel_jacobian,view_error,project_disk,clearance,steer)


def _xy(mask):
    v,u = np.nonzero(mask)
    return np.column_stack((u,v)).astype(float)


def _edge_threat(pixels,uv,box,pad):
    if uv is not None and np.any(np.linalg.norm(pixels[:,None,:]-uv,axis=2)<=pad):
        return True
    nearest = np.clip(pixels,*box)
    return bool(np.any(np.linalg.norm(pixels-nearest,axis=1)<=pad))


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
    banks=[];parts=[]
    for cls in (2,3):
        pts = _xy((label==cls)&valid)
        if not len(pts):
            return None
        banks.append(pts);parts.append((label==cls)&valid)
    allbank = np.concatenate(banks)
    bank_z = np.concatenate([z[m] for m in parts])
    bank_depth = float(np.median(bank_z))
    native_bank = allbank+origin
    u=native_bank[:,0];v=native_bank[:,1]
    bank_bounds = [[float(min(u)),float(min(v))],[float(max(u)),float(max(v))]]
    center = np.array([float(np.median(u)),float(np.median(v))])
    points=[native_bank]
    tool = None
    if tool_uv is not None:
        candidate = np.asarray(tool_uv,dtype=float)
        if candidate.shape==(4,2) and np.isfinite(candidate).all():
            tool = candidate
            points.append(tool)
    pts = np.concatenate(points)
    lo=pts.min(0);hi=pts.max(0)
    x0=max(0,int(np.floor(lo[0]-ROI_MARGIN_PX)))
    y0=max(0,int(np.floor(lo[1]-ROI_MARGIN_PX)))
    x1=min(W,int(np.ceil(hi[0]+ROI_MARGIN_PX+1)))
    y1=min(H,int(np.ceil(hi[1]+ROI_MARGIN_PX+1)))
    if x1<=x0 or y1<=y0:
        return None
    near = np.isfinite(zfull)&(zfull>0)&(zfull<.55*bank_depth)
    near[oy:oy+th,ox:ox+tw] &= (label!=4)&(label!=5)
    if detector is not None:
        dmask,dorigin = detector
        dmask=np.asarray(dmask,dtype=bool);dorigin=np.asarray(dorigin,dtype=float)
        if dmask.ndim!=2 or dorigin.shape!=(2,) or not np.isfinite(dorigin).all():
            raise ValueError('detector visible mask and full-native origin required')
        dox,doy=np.rint(dorigin).astype(int);dh,dw=dmask.shape
        sx0,sx1=max(0,dox),min(W,dox+dw);sy0,sy1=max(0,doy),min(H,doy+dh)
        if sx1>sx0 and sy1>sy0:
            tx,ty=sx0-dox,sy0-doy
            near[sy0:sy1,sx0:sx1] &= ~dmask[ty:ty+sy1-sy0,tx:tx+sx1-sx0]
    blobs,_ = ndimage.label(near)
    ids = sorted(set(np.unique(blobs[y0:y1,x0:x1]))-{0})
    objects=[];truncated_out=[]
    boxes = ndimage.find_objects(blobs)
    for i in ids:
        box = boxes[i-1]
        if box is None:
            continue
        yy,xx = box
        one = blobs[box]==i
        count = int(one.sum())
        if count<MIN_OBJECT_PX:
            continue
        vals = zfull[box][one]
        vals = vals[np.isfinite(vals)&(vals>0)]
        if not len(vals):
            continue
        a=np.array([xx.start,yy.start],dtype=float)
        b=np.array([xx.stop-1,yy.stop-1],dtype=float)
        depth_value=float(np.median(vals))
        truncated = min(xx.start,yy.start)==0 or xx.stop==W or yy.stop==H
        if truncated:
            pixels = np.argwhere(one)[:,::-1]+a
            rec = dict(bounds=[[float(a[0]),float(a[1])],[float(b[0]),float(b[1])]],depth=depth_value,pixels=count)
            truncated_out.append(rec)
            if tool is None:
                raise ValueError('truncated foreground contour without protected tool rays')
            if _edge_threat(pixels,tool,np.asarray(bank_bounds,dtype=float),CLEARANCE_PX):
                raise ValueError('truncated foreground contour threatens protected exposure')
            continue
        objects.append(([float(a[0]),float(a[1])],[float(b[0]),float(b[1])],depth_value))
    out = dict(center=center.tolist(),bank_bounds=bank_bounds,
               bounds=[[float(lo[0]),float(lo[1])],[float(hi[0]),float(hi[1])]],
               depth=bank_depth,objects=objects,shape=[int(W),int(H)],
               tool_uv=None if tool is None else tool.tolist())
    if truncated_out:
        out['truncated']=truncated_out
    return out
