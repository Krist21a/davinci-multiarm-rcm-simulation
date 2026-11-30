"""Signed decoded-RGB-D rule, independent of the immutable raw fixed_depth_patch."""
import numpy as np


def valid(d,far):
    return np.isfinite(d)&(d>0)&(d<=np.float32(far))


def gate(rgb,depth,intr,tcp,tips,mask,rendered_z,*,full_rank,iou,surface_crop=None):
    h,w = depth.shape
    sampled = depth if surface_crop is None else depth[surface_crop]
    if rgb.shape!=(h,w,3) or mask.shape!=sampled.shape or rendered_z.shape!=mask.shape or tuple(intr[:2])!=(w,h):
        raise ValueError('aligned decoded sensors and CAD surfaces required')
    far = intr[3]
    def patch(point):
        if not np.isfinite(point).all() or not 0<point[2]<far:
            return None
        uv = np.array([w/2-.5,h/2-.5])-intr[2]*point[:2]/point[2]
        if not np.isfinite(uv).all():
            return None
        x,y = map(round,uv)
        return (x,y) if 4<=x<w-4 and 4<=y<h-4 else None
    at = patch(tcp)
    if at is None:
        return None,'tcp_bounds'
    x,y = at
    nine = depth[y-4:y+5,x-4:x+5]
    centre = nine[3:6,3:6]
    close = centre[valid(centre,far)].astype(float)
    if len(close):
        if np.max(1000*(close-tcp[2])) < -3.:
            return 'occluded','central_foreground'
    else:
        if np.any(rgb[y-1:y+2,x-1:x+2].min(2)>240):
            return None,'specular_empty_centre'
        ring = nine[valid(nine,far)].astype(float)
        if len(ring) and np.max(1000*(ring-tcp[2])) < -3.:
            return 'occluded','ring_foreground'
    if not full_rank:
        return None,'rank_deficient'
    if not .5<=iou<=1:
        return None,'silhouette_iou'
    ok = valid(sampled,far)&mask&np.isfinite(rendered_z)&(rendered_z>0)
    if ok.sum()<10:
        return None,'surface_support_lt10'
    if np.sqrt(np.mean((sampled[ok].astype(float)-rendered_z[ok])**2))>.0005:
        return None,'surface_depth_rms'
    if len(tips)!=2 or not np.isfinite(tips).all():
        return None,'invalid_blade_geometry'
    for tip in tips:
        at = patch(tip)
        if at is not None:
            x,y = at
            local = depth[y-1:y+2,x-1:x+2]
            ds = local[valid(local,far)].astype(float)
            if len(ds) and np.max(1000*(ds-tip[2])) < -3.:
                return 'occluded','blade_tip_foreground'
    return 'clear','ok'
