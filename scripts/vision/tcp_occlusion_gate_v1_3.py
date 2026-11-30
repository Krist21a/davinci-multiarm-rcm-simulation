"""Signed v1.3 jaw gate: full silhouette, observed surface, and symmetric supported tip veto."""
import numpy as np

from tcp_occlusion_gate_v1_2 import surface, valid


def alignment(visible,amodal,rendered_z):
    if (visible.shape!=rendered_z.shape or amodal.shape!=visible.shape or
            visible.dtype!=bool or amodal.dtype!=bool):
        raise ValueError('aligned binary jaw masks required')
    rendered = np.isfinite(rendered_z)&(rendered_z>0)
    overlap = int((visible&rendered).sum())
    return dict(amodal_iou=float((amodal&rendered).sum()/max(1,(amodal|rendered).sum())),
                precision=overlap/max(1,int(visible.sum())),visible_fraction=overlap/max(1,int(rendered.sum())))


def gate(rgb,depth,intr,tcp,tips,visible,amodal,rendered_z,*,rank,surface_crop=None):
    h,w = depth.shape
    sampled = depth if surface_crop is None else depth[surface_crop]
    if rgb.shape!=(h,w,3) or tuple(intr[:2])!=(w,h) or sampled.shape!=rendered_z.shape:
        raise ValueError('native RGB-D and aligned jaw crop required')
    far = intr[3]
    def centre(p,radius):
        if not np.isfinite(p).all() or not 0<p[2]<far:
            return None
        uv = np.array([w/2-.5,h/2-.5])-intr[2]*p[:2]/p[2]
        if not np.isfinite(uv).all():
            return None
        x,y = map(round,uv)
        return (x,y) if radius<=x<w-radius and radius<=y<h-radius else None
    at = centre(tcp,4)
    if at is None:
        return 'tcp_bounds'
    x,y = at
    nine = depth[y-4:y+5,x-4:x+5]
    three = nine[3:6,3:6]
    ds = three[valid(three,far)].astype(float)
    if len(ds):
        if np.max(1000*(ds-tcp[2])) < -3.:
            return 'central_foreground'
    else:
        if np.any(rgb[y-1:y+2,x-1:x+2].min(2)>240):
            return 'specular_empty_centre'
        ds = nine[valid(nine,far)].astype(float)
        if len(ds) and np.max(1000*(ds-tcp[2])) < -3.:
            return 'ring_foreground'
    if rank!=7:
        return 'rank_deficient'
    a = alignment(visible,amodal,rendered_z)
    if a['amodal_iou']<.50:
        return 'silhouette_iou'
    if a['precision']<.70:
        return 'visible_precision'
    if a['visible_fraction']<.25:
        return 'visible_fraction'
    result = surface(sampled,visible,rendered_z,far)
    if not result['passed']:
        return result['reason']
    if np.shape(tips)!=(2,3) or not np.isfinite(tips).all():
        return 'invalid_blade_geometry'
    blocked = []
    for tip in tips:
        at = centre(tip,1)
        if at is not None:
            x,y = at
            patch = depth[y-1:y+2,x-1:x+2]
            ds = patch[valid(patch,far)].astype(float)
            if len(ds):
                blocked.append(np.max(1000*(ds-tip[2])) < -3.)
    return 'blade_tip_foreground' if blocked and all(blocked) else 'ok'
