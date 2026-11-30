"""Full native signed foreground vetoes; only the surface residual statistic changes."""
import numpy as np

from tcp_occlusion_gate_v1_1 import valid


def surface(depth,mask,rendered_z,far):
    if depth.shape!=mask.shape or mask.shape!=rendered_z.shape:
        raise ValueError('misaligned CAD/sensor support')
    use = valid(depth,far)&mask&np.isfinite(rendered_z)&(rendered_z>0)
    r = depth[use].astype(float)-rendered_z[use]
    count = len(r)
    bias = float(np.median(r)) if count else None
    mad = float(np.median(abs(r-bias))) if count else None
    reason = ('surface_support_lt10' if count<10 else 'surface_median_bias' if abs(bias)>.0005 else
              'surface_spread' if mad>.0015 else 'ok')
    return dict(n=count,bias_m=bias,mad_m=mad,reason=reason,passed=reason=='ok')


def gate(rgb,depth,intr,tcp,tips,mask,rendered_z,*,rank,iou,surface_crop=None):
    h,w = depth.shape
    if rgb.shape!=(h,w,3) or tuple(intr[:2])!=(w,h):
        raise ValueError('native RGB-D and intrinsics required')
    sampled = depth if surface_crop is None else depth[surface_crop]
    def patch(p):
        if not np.isfinite(p).all() or not 0<p[2]<intr[3]:
            return None
        uv = np.array([w/2-.5,h/2-.5])-intr[2]*p[:2]/p[2]
        if not np.isfinite(uv).all():
            return None
        x,y = map(round,uv)
        return (x,y) if 4<=x<w-4 and 4<=y<h-4 else None
    at = patch(tcp)
    if at is None:
        return 'tcp_bounds'
    x,y = at
    nine = depth[y-4:y+5,x-4:x+5]
    centre = nine[3:6,3:6]
    ds = centre[valid(centre,intr[3])].astype(float)
    if len(ds):
        if np.max(1000*(ds-tcp[2])) < -3:
            return 'central_foreground'
    else:
        if np.any(rgb[y-1:y+2,x-1:x+2].min(2)>240):
            return 'specular_empty_centre'
        ds = nine[valid(nine,intr[3])].astype(float)
        if len(ds) and np.max(1000*(ds-tcp[2])) < -3:
            return 'ring_foreground'
    if rank!=7:
        return 'rank_deficient'
    if not .5<=iou<=1:
        return 'silhouette_iou'
    result = surface(sampled,mask,rendered_z,intr[3])
    if not result['passed']:
        return result['reason']
    if len(tips)!=2 or not np.isfinite(tips).all():
        return 'invalid_blade_geometry'
    for tip in tips:
        at = patch(tip)
        if at is not None:
            x,y = at
            local = depth[y-1:y+2,x-1:x+2]
            ds = local[valid(local,intr[3])].astype(float)
            if len(ds) and np.max(1000*(ds-tip[2])) < -3:
                return 'blade_tip_foreground'
    return 'ok'
